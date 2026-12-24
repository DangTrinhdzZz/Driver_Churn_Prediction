"""Churn-state tracking, snapshot generation, and right-censored target labeling."""

import logging

import duckdb
import pandas as pd

from src.config import (
    CONFIRMED_CHURN_DAYS,
    ELIGIBLE_SNAPSHOT_STATUSES,
    OBS_WINDOW_DAYS,
    PENDING_MIN_INACTIVITY_DAYS,
    SNAPSHOT_STEP_DAYS,
)

logger = logging.getLogger(__name__)

_REQUIRED_DAILY_COLUMNS: frozenset[str] = frozenset(
    {"TAXI_ID", "activity_date", "first_active_date", "trip_count", "is_active"}
)
_REQUIRED_STATUS_COLUMNS: frozenset[str] = _REQUIRED_DAILY_COLUMNS | frozenset(
    {"last_active_date", "inactivity_days", "activity_status"}
)
_VALID_STATUS_VALUES: frozenset[str] = frozenset({"active", "pending", "confirmed"})


def compute_inactivity_streaks(
    daily_panel: pd.DataFrame,
    pending_min_days: int = PENDING_MIN_INACTIVITY_DAYS,
    confirmed_days: int = CONFIRMED_CHURN_DAYS,
) -> pd.DataFrame:
    """Compute consecutive inactive days up to each date without looking into the future.

    At each `activity_date`, `inactivity_days` equals the number of days elapsed since
    the taxi's most recent active day (`<= activity_date`):
    - `0` when the taxi drove on `activity_date` (`is_active == True`).
    - `< pending_min_days`: `"active"`.
    - `pending_min_days .. confirmed_days - 1`: `"pending"`.
    - `>= confirmed_days`: `"confirmed"`.

    Args:
        daily_panel: Continuous daily DataFrame per TAXI_ID from `build_daily_activity_panel()`.
        pending_min_days: Consecutive inactive days threshold for Pending Churn (default 14).
        confirmed_days: Consecutive inactive days threshold for Confirmed Churn (default 30).

    Returns:
        DataFrame sorted by `(TAXI_ID, activity_date)` with `last_active_date`,
        `inactivity_days`, and `activity_status` appended.

    Raises:
        ValueError: If required columns are missing, thresholds are invalid, or a taxi starts
            with an inactive row prior to its first active date.
    """
    missing_cols = sorted(_REQUIRED_DAILY_COLUMNS - set(daily_panel.columns))
    if missing_cols:
        raise ValueError(f"daily_panel is missing required columns: {missing_cols}")
    if not (0 < pending_min_days < confirmed_days):
        raise ValueError(
            f"Thresholds must satisfy 0 < pending_min_days ({pending_min_days}) "
            f"< confirmed_days ({confirmed_days})."
        )
    if daily_panel.empty:
        raise ValueError("daily_panel must not be empty.")

    with duckdb.connect(database=":memory:") as con:
        con.register("daily_input", daily_panel)
        # Cửa sổ trượt CHỈ nhìn từ quá khứ tới đúng ngày hiện tại (UNBOUNDED PRECEDING -> CURRENT ROW)
        # để tìm ngày có chạy gần nhất (last_active_date), tuyệt đối không nhìn sang ngày hôm sau.
        result = con.execute(
            """
            WITH tracked AS (
                SELECT
                    CAST(TAXI_ID AS BIGINT) AS TAXI_ID,
                    CAST(activity_date AS DATE) AS activity_date,
                    CAST(first_active_date AS DATE) AS first_active_date,
                    CAST(trip_count AS INTEGER) AS trip_count,
                    CAST(is_active AS BOOLEAN) AS is_active,
                    MAX(
                        CASE WHEN CAST(is_active AS BOOLEAN) THEN CAST(activity_date AS DATE) END
                    ) OVER (
                        PARTITION BY TAXI_ID
                        ORDER BY CAST(activity_date AS DATE) ASC
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS last_active_date
                FROM daily_input
            )
            SELECT
                TAXI_ID,
                activity_date,
                first_active_date,
                trip_count,
                is_active,
                last_active_date,
                -- Số ngày nghỉ liên tiếp = ngày hiện tại trừ ngày hoạt động gần nhất
                CAST(date_diff('day', last_active_date, activity_date) AS INTEGER)
                    AS inactivity_days,
                CASE
                    WHEN date_diff('day', last_active_date, activity_date) >= ? THEN 'confirmed'
                    WHEN date_diff('day', last_active_date, activity_date) >= ? THEN 'pending'
                    ELSE 'active'
                END AS activity_status
            FROM tracked
            ORDER BY TAXI_ID ASC, activity_date ASC
            """,
            [confirmed_days, pending_min_days],
        ).df()

    if result["last_active_date"].isna().any():
        raise ValueError("Found inactive rows before a taxi's first active date.")

    logger.info(
        "Computed inactivity streaks for %d rows (%d taxis).",
        len(result),
        result["TAXI_ID"].nunique(),
    )
    return result


def create_observation_snapshots(
    status_df: pd.DataFrame,
    obs_window_days: int = OBS_WINDOW_DAYS,
    snapshot_step_days: int = SNAPSHOT_STEP_DAYS,
    eligible_statuses: tuple[str, ...] = ELIGIBLE_SNAPSHOT_STATUSES,
) -> pd.DataFrame:
    """Filter valid observation snapshots `(TAXI_ID, observation_date)` without future leakage.

    Snapshot selection rules:
    1. Sufficient history: `history_days = (observation_date - first_active_date) + 1 >= obs_window_days`
       so the full lookback window `[observation_date - obs_window_days + 1, observation_date]` exists.
    2. Eligible cohort: `activity_status` at `observation_date` is in `eligible_statuses`
       (default `("active", "pending")`, excluding taxis already in `"confirmed"` churn).
    3. Periodic schedule: `observation_date` falls on `anchor_date + k * snapshot_step_days`,
       where `anchor_date = MIN(first_active_date) + (obs_window_days - 1)` is the earliest
       date with a full observation window.

    Args:
        status_df: Output DataFrame from `compute_inactivity_streaks()`.
        obs_window_days: Required lookback history in days (default 30).
        snapshot_step_days: Step in days between consecutive cohort dates (default 7).
        eligible_statuses: Allowed `activity_status` values at `observation_date`.

    Returns:
        DataFrame of valid observation snapshots sorted by `(observation_date, TAXI_ID)`.

    Raises:
        ValueError: If required columns are missing or window/step/status parameters are invalid.
    """
    missing_cols = sorted(_REQUIRED_STATUS_COLUMNS - set(status_df.columns))
    if missing_cols:
        raise ValueError(f"status_df is missing required columns: {missing_cols}")
    if obs_window_days <= 0 or snapshot_step_days <= 0:
        raise ValueError("obs_window_days and snapshot_step_days must be positive integers.")
    if not eligible_statuses or any(s not in _VALID_STATUS_VALUES for s in eligible_statuses):
        raise ValueError(
            f"eligible_statuses must be a non-empty subset of {sorted(_VALID_STATUS_VALUES)}."
        )
    if status_df.empty:
        raise ValueError("status_df must not be empty.")

    status_list = list(eligible_statuses)
    placeholders = ", ".join(["?"] * len(status_list))

    with duckdb.connect(database=":memory:") as con:
        con.register("status_input", status_df)
        # Mốc chốt đầu tiên (anchor_date) = ngày đầu hệ thống + (obs_window_days - 1),
        # chỉ dựa vào điểm bắt đầu quá khứ nên hoàn toàn không phụ thuộc dữ liệu tương lai.
        snapshots = con.execute(
            f"""
            WITH anchor AS (
                SELECT
                    CAST(MIN(first_active_date) AS DATE)
                    + (CAST(? AS INTEGER) - 1) * INTERVAL 1 DAY AS anchor_date
                FROM status_input
            ),
            candidates AS (
                SELECT
                    CAST(s.TAXI_ID AS BIGINT) AS TAXI_ID,
                    CAST(s.activity_date AS DATE) AS observation_date,
                    CAST(s.first_active_date AS DATE) AS first_active_date,
                    CAST(
                        date_diff('day', CAST(s.first_active_date AS DATE), CAST(s.activity_date AS DATE)) + 1
                        AS INTEGER
                    ) AS history_days,
                    CAST(s.last_active_date AS DATE) AS last_active_date,
                    CAST(s.trip_count AS INTEGER) AS trip_count,
                    CAST(s.inactivity_days AS INTEGER) AS inactivity_days,
                    CAST(s.activity_status AS VARCHAR) AS activity_status,
                    date_diff('day', CAST(a.anchor_date AS DATE), CAST(s.activity_date AS DATE))
                        AS days_from_anchor
                FROM status_input AS s
                CROSS JOIN anchor AS a
            )
            SELECT
                TAXI_ID,
                observation_date,
                first_active_date,
                history_days,
                last_active_date,
                trip_count,
                inactivity_days,
                activity_status
            FROM candidates
            WHERE history_days >= ?
              AND days_from_anchor >= 0
              AND (days_from_anchor % ?) = 0
              AND activity_status IN ({placeholders})
            ORDER BY observation_date ASC, TAXI_ID ASC
            """,
            [obs_window_days, obs_window_days, snapshot_step_days, *status_list],
        ).df()

    logger.info(
        "Created %d observation snapshots across %d dates (%d taxis).",
        len(snapshots),
        snapshots["observation_date"].nunique(),
        snapshots["TAXI_ID"].nunique(),
    )
    return snapshots
