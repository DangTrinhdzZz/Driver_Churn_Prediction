"""Unit tests for churn streak tracking in src/target_engineering.py using toy datasets."""

from datetime import date

import pandas as pd
import pytest

from src.target_engineering import (
    compute_inactivity_streaks,
    create_observation_snapshots,
)


def _build_toy_daily_panel() -> pd.DataFrame:
    """Create a 9-row toy daily panel (7 days for Taxi 101 + 2 days for Taxi 102).

    With pending_min_days=2 and confirmed_days=4, Taxi 101's hand-verifiable sequence:
    - Jul 01: 3 trips (active)   -> streak = 0 -> 'active'
    - Jul 02: 0 trips (inactive) -> streak = 1 -> 'active'   (< 2)
    - Jul 03: 0 trips (inactive) -> streak = 2 -> 'pending'  (== 2, boundary)
    - Jul 04: 0 trips (inactive) -> streak = 3 -> 'pending'
    - Jul 05: 0 trips (inactive) -> streak = 4 -> 'confirmed' (== 4, boundary)
    - Jul 06: 2 trips (active)   -> streak = 0 -> 'active'   (comeback resets streak!)
    - Jul 07: 0 trips (inactive) -> streak = 1 -> 'active'
    """
    rows = [
        (101, date(2013, 7, 1), date(2013, 7, 1), 3, True),
        (101, date(2013, 7, 2), date(2013, 7, 1), 0, False),
        (101, date(2013, 7, 3), date(2013, 7, 1), 0, False),
        (101, date(2013, 7, 4), date(2013, 7, 1), 0, False),
        (101, date(2013, 7, 5), date(2013, 7, 1), 0, False),
        (101, date(2013, 7, 6), date(2013, 7, 1), 2, True),
        (101, date(2013, 7, 7), date(2013, 7, 1), 0, False),
        # Second taxi to confirm PARTITION BY TAXI_ID never mixes streaks across taxis
        (102, date(2013, 7, 6), date(2013, 7, 6), 1, True),
        (102, date(2013, 7, 7), date(2013, 7, 6), 0, False),
    ]
    return pd.DataFrame(
        rows,
        columns=["TAXI_ID", "activity_date", "first_active_date", "trip_count", "is_active"],
    )


def test_compute_inactivity_streaks_on_toy_dataset() -> None:
    """Verify streak counting, threshold boundaries, comeback reset, and taxi isolation."""
    toy_df = _build_toy_daily_panel()

    res = compute_inactivity_streaks(toy_df, pending_min_days=2, confirmed_days=4)

    r101 = res.loc[res["TAXI_ID"] == 101]
    assert list(r101["inactivity_days"]) == [0, 1, 2, 3, 4, 0, 1]
    assert list(r101["activity_status"]) == [
        "active",
        "active",
        "pending",
        "pending",
        "confirmed",
        "active",
        "active",
    ]

    r102 = res.loc[res["TAXI_ID"] == 102]
    assert list(r102["inactivity_days"]) == [0, 1]
    assert list(r102["activity_status"]) == ["active", "active"]


def test_compute_inactivity_streaks_has_zero_future_leakage() -> None:
    """Past streaks up to Jul 04 must be identical whether future comeback on Jul 06 exists."""
    full_df = _build_toy_daily_panel()
    past_only_df = full_df.loc[full_df["activity_date"] <= date(2013, 7, 4)].copy()

    full_res = compute_inactivity_streaks(full_df, pending_min_days=2, confirmed_days=4)
    past_res = compute_inactivity_streaks(past_only_df, pending_min_days=2, confirmed_days=4)

    full_prefix = full_res.loc[
        full_res["activity_date"] <= pd.Timestamp("2013-07-04")
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(full_prefix, past_res.reset_index(drop=True))


def test_compute_inactivity_streaks_rejects_invalid_inputs() -> None:
    """Missing columns, invalid thresholds, or leading inactive rows must raise ValueError."""
    toy_df = _build_toy_daily_panel()

    with pytest.raises(ValueError, match="missing required columns"):
        compute_inactivity_streaks(toy_df.drop(columns=["is_active"]))

    with pytest.raises(ValueError, match="Thresholds"):
        compute_inactivity_streaks(toy_df, pending_min_days=14, confirmed_days=14)

    bad_leading_inactive = pd.DataFrame(
        [(101, date(2013, 7, 1), date(2013, 7, 2), 0, False)],
        columns=["TAXI_ID", "activity_date", "first_active_date", "trip_count", "is_active"],
    )
    with pytest.raises(ValueError, match="before a taxi's first active date"):
        compute_inactivity_streaks(bad_leading_inactive)


def test_create_observation_snapshots_on_toy_dataset() -> None:
    """Verify history_days filter, periodic step grid, late-joiner handling, and confirmed exclusion.

    Toy setup using _build_toy_daily_panel() (Jul 01..Jul 07):
    - Streaks computed with pending_min_days=2, confirmed_days=4:
      Taxi 101 (first_active=Jul 01):
        Jul 01: active(0), history=1
        Jul 02: active(1), history=2
        Jul 03: pending(2), history=3  <-- anchor_date (obs_window_days=3) -> INCLUDED!
        Jul 04: pending(3), history=4  (off 2-day grid)
        Jul 05: confirmed(4), history=5 <-- on 2-day grid, but status='confirmed' -> EXCLUDED!
        Jul 06: active(0), history=6   (off 2-day grid)
        Jul 07: active(1), history=7   <-- on 2-day grid, status='active' -> INCLUDED!
      Taxi 102 (late joiner, first_active=Jul 06):
        Jul 07: active(1), but history=2 < obs_window_days=3 -> EXCLUDED!
    Expected snapshots: exactly 2 rows for Taxi 101 on Jul 03 and Jul 07.
    """
    status_df = compute_inactivity_streaks(
        _build_toy_daily_panel(), pending_min_days=2, confirmed_days=4
    )

    snaps = create_observation_snapshots(
        status_df,
        obs_window_days=3,
        snapshot_step_days=2,
        eligible_statuses=("active", "pending"),
    )

    assert len(snaps) == 2
    assert list(snaps["TAXI_ID"]) == [101, 101]
    assert [str(d)[:10] for d in snaps["observation_date"]] == ["2013-07-03", "2013-07-07"]
    assert list(snaps["history_days"]) == [3, 7]
    assert list(snaps["activity_status"]) == ["pending", "active"]


def test_create_observation_snapshots_has_zero_future_leakage() -> None:
    """Snapshots up to Jul 04 must be identical whether future rows Jul 05..07 exist."""
    status_full = compute_inactivity_streaks(
        _build_toy_daily_panel(), pending_min_days=2, confirmed_days=4
    )
    status_past = status_full.loc[
        status_full["activity_date"] <= pd.Timestamp("2013-07-04")
    ].copy()

    snaps_full = create_observation_snapshots(
        status_full, obs_window_days=3, snapshot_step_days=1
    )
    snaps_past = create_observation_snapshots(
        status_past, obs_window_days=3, snapshot_step_days=1
    )

    snaps_full_prefix = snaps_full.loc[
        snaps_full["observation_date"] <= pd.Timestamp("2013-07-04")
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(snaps_full_prefix, snaps_past.reset_index(drop=True))


def test_create_observation_snapshots_rejects_invalid_params() -> None:
    """Invalid window, step, or status values must raise ValueError."""
    status_df = compute_inactivity_streaks(
        _build_toy_daily_panel(), pending_min_days=2, confirmed_days=4
    )

    with pytest.raises(ValueError, match="positive integers"):
        create_observation_snapshots(status_df, obs_window_days=0)
    with pytest.raises(ValueError, match="positive integers"):
        create_observation_snapshots(status_df, snapshot_step_days=-1)
    with pytest.raises(ValueError, match="eligible_statuses"):
        create_observation_snapshots(status_df, eligible_statuses=("unknown",))
