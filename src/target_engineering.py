"""Churn-state tracking, snapshot generation, and right-censored target labeling."""

import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import (
    CONFIRMED_CHURN_DAYS,
    ELIGIBLE_SNAPSHOT_STATUSES,
    LABELED_SNAPSHOTS_PARQUET,
    OBS_WINDOW_DAYS,
    PENDING_MIN_INACTIVITY_DAYS,
    PRED_WINDOW_DAYS,
    RANDOM_SEED,
    RESULTS_DIR,
    SNAPSHOT_STEP_DAYS,
)

logger = logging.getLogger(__name__)

LABEL_VALIDATION_REPORT_MD: Path = RESULTS_DIR / "label_validation_report.md"

_REQUIRED_DAILY_COLUMNS: frozenset[str] = frozenset(
    {"TAXI_ID", "activity_date", "first_active_date", "trip_count", "is_active"}
)
_REQUIRED_STATUS_COLUMNS: frozenset[str] = _REQUIRED_DAILY_COLUMNS | frozenset(
    {"last_active_date", "inactivity_days", "activity_status"}
)
_REQUIRED_SNAPSHOT_COLUMNS: frozenset[str] = frozenset(
    {
        "TAXI_ID",
        "observation_date",
        "first_active_date",
        "history_days",
        "last_active_date",
        "trip_count",
        "inactivity_days",
        "activity_status",
    }
)
_REQUIRED_LABELED_COLUMNS: frozenset[str] = _REQUIRED_SNAPSHOT_COLUMNS | frozenset(
    {"future_days_available", "max_future_inactivity_days", "is_censored", "target_churn"}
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


def assign_target_labels(
    snapshots_df: pd.DataFrame,
    status_df: pd.DataFrame,
    pred_window_days: int = PRED_WINDOW_DAYS,
    confirmed_days: int = CONFIRMED_CHURN_DAYS,
    drop_censored: bool = True,
    output_parquet_path: Path | None = LABELED_SNAPSHOTS_PARQUET,
) -> pd.DataFrame:
    """Assign 30-day forward churn labels and handle right-censored observations.

    Labeling rules for each `(TAXI_ID, observation_date = t)`:
    1. Right-censoring: If `future_days_available = (global_max_date - t) < pred_window_days`,
       we cannot observe the full prediction window uniformly -> `is_censored = True` and
       `target_churn = <NA>` (never forced to `0`).
    2. Uncensored (`future_days_available >= pred_window_days`): Inspect strictly future days
       `(t, t + pred_window_days]`. If `MAX(inactivity_days) >= confirmed_days`, assign
       `target_churn = 1`, else `0`.

    Args:
        snapshots_df: Candidate observation snapshots from `create_observation_snapshots()`.
        status_df: Full daily status table from `compute_inactivity_streaks()`.
        pred_window_days: Future lookahead horizon in days (default 30).
        confirmed_days: Consecutive inactive days defining Confirmed Churn (default 30).
        drop_censored: If True (default), exclude censored rows and cast `target_churn` to int64.
            If False, retain censored rows with nullable `Int64` (`<NA>`) for audit/reporting.
        output_parquet_path: Optional Parquet path to save **uncensored** labeled snapshots.

    Returns:
        Labeled DataFrame sorted by `(observation_date, TAXI_ID)`.
    """
    missing_snap = sorted(_REQUIRED_SNAPSHOT_COLUMNS - set(snapshots_df.columns))
    if missing_snap:
        raise ValueError(f"snapshots_df is missing required columns: {missing_snap}")
    missing_stat = sorted(_REQUIRED_STATUS_COLUMNS - set(status_df.columns))
    if missing_stat:
        raise ValueError(f"status_df is missing required columns: {missing_stat}")
    if pred_window_days <= 0 or confirmed_days <= 0:
        raise ValueError("pred_window_days and confirmed_days must be positive integers.")
    if snapshots_df.empty or status_df.empty:
        raise ValueError("snapshots_df and status_df must not be empty.")

    with duckdb.connect(database=":memory:") as con:
        con.register("snaps_input", snapshots_df)
        con.register("status_input", status_df)
        # Chỉ nối vào cửa sổ tương lai NGHIÊM NGẶT sau mốc quan sát: (t, t + pred_window_days].
        # Nếu số ngày còn lại tới cuối bộ dữ liệu < pred_window_days -> gắn cờ is_censored = True,
        # target_churn = NULL (tuyệt đối không gán 0 để tránh thiên lệch ở cuối kỳ).
        labeled = con.execute(
            """
            WITH bounds AS (
                SELECT MAX(CAST(activity_date AS DATE)) AS global_max_date
                FROM status_input
            ),
            future_agg AS (
                SELECT
                    CAST(s.TAXI_ID AS BIGINT) AS TAXI_ID,
                    CAST(s.observation_date AS DATE) AS observation_date,
                    CAST(s.first_active_date AS DATE) AS first_active_date,
                    CAST(s.history_days AS INTEGER) AS history_days,
                    CAST(s.last_active_date AS DATE) AS last_active_date,
                    CAST(s.trip_count AS INTEGER) AS trip_count,
                    CAST(s.inactivity_days AS INTEGER) AS inactivity_days,
                    CAST(s.activity_status AS VARCHAR) AS activity_status,
                    CAST(
                        date_diff('day', CAST(s.observation_date AS DATE), b.global_max_date)
                        AS INTEGER
                    ) AS future_days_available,
                    CAST(COALESCE(MAX(f.inactivity_days), 0) AS INTEGER)
                        AS max_future_inactivity_days
                FROM snaps_input AS s
                CROSS JOIN bounds AS b
                LEFT JOIN status_input AS f
                    ON CAST(f.TAXI_ID AS BIGINT) = CAST(s.TAXI_ID AS BIGINT)
                    AND CAST(f.activity_date AS DATE) > CAST(s.observation_date AS DATE)
                    AND CAST(f.activity_date AS DATE)
                        <= CAST(s.observation_date AS DATE) + CAST(? AS INTEGER) * INTERVAL 1 DAY
                GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9
            )
            SELECT
                *,
                (future_days_available < ?) AS is_censored,
                CASE
                    WHEN future_days_available < ? THEN NULL
                    WHEN max_future_inactivity_days >= ? THEN 1
                    ELSE 0
                END AS target_churn
            FROM future_agg
            ORDER BY observation_date ASC, TAXI_ID ASC
            """,
            [pred_window_days, pred_window_days, pred_window_days, confirmed_days],
        ).df()

    labeled["target_churn"] = labeled["target_churn"].astype("Int64")
    uncensored_df = labeled.loc[~labeled["is_censored"]].copy()
    uncensored_df["target_churn"] = uncensored_df["target_churn"].astype("int64")

    if output_parquet_path is not None:
        output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        uncensored_df.to_parquet(output_parquet_path, index=False)
        logger.info(
            "Saved %d uncensored labeled snapshots to %s (excluded %d censored rows).",
            len(uncensored_df),
            output_parquet_path,
            int(labeled["is_censored"].sum()),
        )

    return uncensored_df.reset_index(drop=True) if drop_censored else labeled


def validate_labels(
    all_labeled_df: pd.DataFrame,
    confirmed_days: int = CONFIRMED_CHURN_DAYS,
    sample_size: int = 8,
    random_seed: int = RANDOM_SEED,
    report_path: Path | None = LABEL_VALIDATION_REPORT_MD,
) -> dict[str, object]:
    """Audit target label invariants, summarize monthly rates, and export manual-check samples.

    Args:
        all_labeled_df: Full output of `assign_target_labels(..., drop_censored=False)`.
        confirmed_days: Confirmed Churn threshold (default 30) to verify no pre-churned rows leaked.
        sample_size: Number of uncensored snapshots (split across positive & negative) to sample.
        random_seed: Fixed seed for reproducible random sampling.
        report_path: Optional Markdown file path (`results/label_validation_report.md`).

    Returns:
        Dictionary containing global counts, `monthly_summary`, and `sampled_cases`.

    Raises:
        ValueError: If columns are missing, censored rows have non-null targets, uncensored rows
            contain invalid labels, or already-confirmed taxis leaked into snapshots.
    """
    missing_cols = sorted(_REQUIRED_LABELED_COLUMNS - set(all_labeled_df.columns))
    if missing_cols:
        raise ValueError(f"all_labeled_df is missing required columns: {missing_cols}")
    if sample_size <= 0 or all_labeled_df.empty:
        raise ValueError("all_labeled_df must be non-empty and sample_size > 0.")

    # 3 khóa bảo hiểm: không lọt xe đã churn sẵn, dòng censored không gán 0/1, dòng thường chỉ {0, 1}
    if (all_labeled_df["inactivity_days"] >= confirmed_days).any():
        raise ValueError("Found snapshots already in Confirmed Churn at observation_date.")
    censored_mask = all_labeled_df["is_censored"].astype(bool)
    if all_labeled_df.loc[censored_mask, "target_churn"].notna().any():
        raise ValueError("Censored rows must have <NA> target_churn, never 0 or 1.")
    uncensored = all_labeled_df.loc[~censored_mask].sort_values(
        ["observation_date", "TAXI_ID"]
    )
    if uncensored["target_churn"].isna().any() or not set(
        uncensored["target_churn"].astype(int).unique()
    ).issubset({0, 1}):
        raise ValueError("Uncensored rows must have target_churn strictly in {0, 1}.")

    df = all_labeled_df.copy()
    df["month"] = pd.to_datetime(df["observation_date"]).dt.strftime("%Y-%m")
    monthly_summary: list[dict[str, int | float | str]] = []
    for month, grp in df.groupby("month", sort=True):
        c_mask = grp["is_censored"].astype(bool)
        pos = int((~c_mask & (grp["target_churn"] == 1)).sum())
        neg = int((~c_mask & (grp["target_churn"] == 0)).sum())
        cens = int(c_mask.sum())
        denom = pos + neg
        monthly_summary.append(
            {
                "month": str(month),
                "total": len(grp),
                "positive": pos,
                "negative": neg,
                "censored": cens,
                "positive_rate": round(pos / denom, 6) if denom > 0 else 0.0,
            }
        )

    # Bốc mẫu ngẫu nhiên tái lập (cố định seed) gồm cả ca churn=1 và churn=0 để kiểm tra bằng mắt
    rng = np.random.default_rng(random_seed)
    pos_pool = uncensored.loc[uncensored["target_churn"] == 1]
    neg_pool = uncensored.loc[uncensored["target_churn"] == 0]
    n_pos = min(len(pos_pool), sample_size // 2)
    n_neg = min(len(neg_pool), sample_size - n_pos)
    picked_parts = []
    if n_pos > 0:
        picked_parts.append(pos_pool.iloc[np.sort(rng.choice(len(pos_pool), n_pos, replace=False))])
    if n_neg > 0:
        picked_parts.append(neg_pool.iloc[np.sort(rng.choice(len(neg_pool), n_neg, replace=False))])
    sampled_df = pd.concat(picked_parts, ignore_index=True) if picked_parts else uncensored.head(0)

    sampled_cases = [
        {
            "TAXI_ID": int(r.TAXI_ID),
            "observation_date": str(r.observation_date)[:10],
            "activity_status": str(r.activity_status),
            "inactivity_days": int(r.inactivity_days),
            "max_future_inactivity_days": int(r.max_future_inactivity_days),
            "target_churn": int(r.target_churn),
        }
        for r in sampled_df.itertuples(index=False)
    ]

    pos_total = int((uncensored["target_churn"] == 1).sum())
    neg_total = int((uncensored["target_churn"] == 0).sum())
    cens_total = int(censored_mask.sum())
    uncens_total = len(uncensored)
    report_data: dict[str, object] = {
        "total_snapshots": len(all_labeled_df),
        "uncensored_count": uncens_total,
        "positive_count": pos_total,
        "negative_count": neg_total,
        "censored_count": cens_total,
        "positive_rate": round(pos_total / uncens_total, 6) if uncens_total > 0 else 0.0,
        "monthly_summary": monthly_summary,
        "sampled_cases": sampled_cases,
    }

    if report_path is not None:
        lines = [
            "# Target Label Validation Report (T01.6)",
            "",
            "## 1. Overall Summary",
            f"- **Total candidate snapshots:** {len(all_labeled_df):,}",
            f"- **Valid uncensored snapshots:** {uncens_total:,}",
            f"- **Positive (`target_churn = 1`):** {pos_total:,} ({report_data['positive_rate']:.2%})",
            f"- **Negative (`target_churn = 0`):** {neg_total:,}",
            f"- **Right-censored (excluded, `<NA>`):** {cens_total:,}",
            "",
            "## 2. Monthly Label Distribution",
            "| Month | Total | Positive (1) | Negative (0) | Censored | Churn Rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            *[
                f"| {m['month']} | {m['total']:,} | {m['positive']:,} | {m['negative']:,} "
                f"| {m['censored']:,} | {m['positive_rate']:.2%} |"
                for m in monthly_summary
            ],
            "",
            f"## 3. Random Sample for Manual Verification (seed={random_seed})",
            "| TAXI_ID | Observation Date | Status at t | Streak at t | Max Future 30d Streak | Target |",
            "| ---: | --- | --- | ---: | ---: | ---: |",
            *[
                f"| {c['TAXI_ID']} | {c['observation_date']} | {c['activity_status']} "
                f"| {c['inactivity_days']} | {c['max_future_inactivity_days']} | {c['target_churn']} |"
                for c in sampled_cases
            ],
            "",
        ]
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Saved label validation report to %s", report_path)

    return report_data
