"""Unit tests for raw data profiling in src/data_preprocessing.py using toy CSVs."""

import json
from pathlib import Path

import duckdb
import pytest

from src.data_preprocessing import (
    build_daily_activity_panel,
    clean_trips_data,
    profile_raw_data,
)


def _write_toy_csv(path: Path, rows: list[str]) -> Path:
    """Write a small synthetic UCI-format CSV for deterministic unit tests."""
    header = (
        '"TRIP_ID","CALL_TYPE","ORIGIN_CALL","ORIGIN_STAND",'
        '"TAXI_ID","TIMESTAMP","DAY_TYPE","MISSING_DATA","POLYLINE"'
    )
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def test_profile_raw_data_on_toy_dataset(tmp_path: Path) -> None:
    """Verify counts, duplicates, nulls, MISSING_DATA, and 1 missing calendar day.

    Toy data (6 rows, hand-verifiable):
    - 2013-07-01 (1372636800): TAXI 1 (TRIP 1), TAXI 2 (TRIP 2)
    - 2013-07-02: NO TRIPS -> 1 missing calendar day between July 1 and July 3
    - 2013-07-03 (1372809600): TAXI 1 duplicate TRIP 1, TAXI 2 TRIP 3 (MISSING_DATA=True),
      1 row with null TAXI_ID (TRIP 4), 1 row with null TIMESTAMP (TRIP 5)
    """
    toy_csv = _write_toy_csv(
        tmp_path / "toy_train.csv",
        [
            '"T1","C","","","101","1372636800","A","False","[[-8.6,41.1]]"',
            '"T2","B","","7","102","1372636860","A","False","[[-8.6,41.1]]"',
            '"T1","C","","","101","1372809600","A","False","[[-8.6,41.1]]"',
            '"T3","A","12","","102","1372809660","A","True","[]"',
            '"T4","C","","","","1372809720","A","False","[[-8.6,41.1]]"',
            '"T5","C","","","101","","A","False","[[-8.6,41.1]]"',
        ],
    )
    report_out = tmp_path / "report.json"

    report = profile_raw_data(raw_csv_path=toy_csv, report_path=report_out)

    assert report["total_rows"] == 6
    assert report["distinct_trip_ids"] == 5  # T1 appears twice -> 6 - 5 = 1 duplicate
    assert report["duplicate_trip_id_rows"] == 1
    assert report["distinct_taxi_ids"] == 2  # 101 and 102 (null ignored by COUNT DISTINCT)
    assert report["null_taxi_id_rows"] == 1
    assert report["null_timestamp_rows"] == 1
    assert report["missing_data_true_rows"] == 1
    assert report["expected_calendar_days"] == 3  # July 1, 2, 3
    assert report["distinct_active_days"] == 2  # July 1 and July 3
    assert report["missing_calendar_days"] == 1  # July 2 has no trips
    assert report["min_timestamp_utc"] == "2013-07-01T00:00:00"  # Strictly UTC, not local +07:00
    assert report_out.exists()
    assert json.loads(report_out.read_text(encoding="utf-8"))["total_rows"] == 6


def test_profile_raw_data_raises_when_column_missing(tmp_path: Path) -> None:
    """Missing any of the 9 required UCI columns must raise ValueError."""
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text('"TRIP_ID","TAXI_ID"\n"T1","101"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Missing required UCI columns"):
        profile_raw_data(raw_csv_path=bad_csv, report_path=None)


def test_profile_raw_data_raises_when_file_not_found(tmp_path: Path) -> None:
    """Non-existent CSV path must raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        profile_raw_data(raw_csv_path=tmp_path / "does_not_exist.csv", report_path=None)


def test_clean_trips_data_on_toy_dataset(tmp_path: Path) -> None:
    """Verify invalid filtering, TRIP_ID deduplication priority, MISSING_DATA flag, and GPS parsing.

    Toy data (7 rows -> hand-verifiable):
    - Row 1 & 2: Duplicate TRIP_ID 'T1' for TAXI 101 at 1372636800 (2013-07-01 00:00:00 UTC).
      Row 1 has 1 GPS point, Row 2 has 3 GPS points -> must keep Row 2 (gps_points_count=3).
    - Row 3 & 4: Duplicate TRIP_ID 'T2' for TAXI 102.
      Row 3 has MISSING_DATA=True (long string), Row 4 has MISSING_DATA=False (2 points)
      -> must keep Row 4 because missing_data=False takes priority over poly_len.
    - Row 5: Valid TRIP_ID 'T3' with MISSING_DATA=True and empty '[]' -> must BE KEPT with
      missing_data=True, gps_points_count=0, start_lon=None.
    - Row 6: Null TAXI_ID ('T4') -> dropped as invalid.
    - Row 7: Null TIMESTAMP ('T5') -> dropped as invalid.
    Expected: raw=7, dropped_invalid=2, dropped_duplicate=2, clean=3 (T1, T2, T3).
    """
    toy_csv = _write_toy_csv(
        tmp_path / "toy_clean.csv",
        [
            '"T1","C","","","101","1372636800","A","False","[[-8.61,41.14]]"',
            '"T1","C","","","101","1372636800","A","False","[[-8.61,41.14],[-8.62,41.15],[-8.63,41.16]]"',
            '"T2","B","","7","102","1372636860","A","True","[[-8.60,41.10],[-8.61,41.11],[-8.62,41.12]]"',
            '"T2","B","","7","102","1372636860","A","False","[[-8.64,41.17],[-8.65,41.18]]"',
            '"T3","A","99","","101","1372809600","A","True","[]"',
            '"T4","C","","","","1372809720","A","False","[[-8.6,41.1]]"',
            '"T5","C","","","101","","A","False","[[-8.6,41.1]]"',
        ],
    )
    out_parquet = tmp_path / "trips_clean.parquet"

    summary = clean_trips_data(raw_csv_path=toy_csv, output_parquet_path=out_parquet)

    assert summary["raw_rows"] == 7
    assert summary["dropped_invalid_rows"] == 2
    assert summary["dropped_duplicate_rows"] == 2
    assert summary["clean_rows"] == 3
    assert out_parquet.exists()

    df = duckdb.query(f"SELECT * FROM read_parquet('{out_parquet}') ORDER BY TRIP_ID").df()
    assert list(df["TRIP_ID"]) == ["T1", "T2", "T3"]
    assert df["TAXI_ID"].isna().sum() == 0
    assert df["TIMESTAMP"].isna().sum() == 0

    # T1 kept the 3-point trajectory from (-8.61, 41.14) to (-8.63, 41.16)
    row_t1 = df.loc[df["TRIP_ID"] == "T1"].iloc[0]
    assert row_t1["gps_points_count"] == 3
    assert row_t1["start_lon"] == pytest.approx(-8.61)
    assert row_t1["end_lat"] == pytest.approx(41.16)
    assert str(row_t1["trip_date"])[:10] == "2013-07-01"

    # T2 kept the MISSING_DATA=False record (2 points) over the MISSING_DATA=True record
    row_t2 = df.loc[df["TRIP_ID"] == "T2"].iloc[0]
    assert bool(row_t2["missing_data"]) is False
    assert row_t2["gps_points_count"] == 2

    # T3 kept despite MISSING_DATA=True and empty POLYLINE '[]'
    row_t3 = df.loc[df["TRIP_ID"] == "T3"].iloc[0]
    assert bool(row_t3["missing_data"]) is True
    assert row_t3["gps_points_count"] == 0
    assert row_t3["start_lon"] is None or str(row_t3["start_lon"]) == "nan"


def test_build_daily_activity_panel_on_toy_dataset(tmp_path: Path) -> None:
    """Verify continuous grid from first_active_date to global_max_date and 100% trip match.

    Toy data (5 clean trips across 2013-07-01 .. 2013-07-04, hand-verifiable):
    - TAXI 101 starts 2013-07-01 (2 trips), skips 07-02 (0), drives 07-03 (1 trip), skips 07-04 (0)
      -> 4 daily rows: trip_count = [2, 0, 1, 0], sum = 3.
    - TAXI 102 joins late on 2013-07-03 (1 trip), drives 07-04 (1 trip)
      -> 2 daily rows (NO fake rows on 07-01 or 07-02!): trip_count = [1, 1], sum = 2.
    Totals: 6 panel rows, 2 taxis, 4 active days, 2 inactive days, 5 total trips == 5 source trips.
    """
    toy_csv = _write_toy_csv(
        tmp_path / "toy_panel.csv",
        [
            '"T1","C","","","101","1372636800","A","False","[[-8.6,41.1]]"',  # 2013-07-01
            '"T2","C","","","101","1372640400","A","False","[[-8.6,41.1]]"',  # 2013-07-01
            '"T3","C","","","101","1372809600","A","False","[[-8.6,41.1]]"',  # 2013-07-03
            '"T4","B","","7","102","1372809660","A","False","[[-8.6,41.1]]"',  # 2013-07-03
            '"T5","B","","7","102","1372896000","A","False","[[-8.6,41.1]]"',  # 2013-07-04
        ],
    )
    clean_parquet = tmp_path / "trips_clean.parquet"
    daily_parquet = tmp_path / "taxi_daily.parquet"
    clean_trips_data(raw_csv_path=toy_csv, output_parquet_path=clean_parquet)

    summary = build_daily_activity_panel(
        clean_parquet_path=clean_parquet,
        output_parquet_path=daily_parquet,
    )

    assert summary["total_panel_rows"] == 6
    assert summary["distinct_taxi_ids"] == 2
    assert summary["active_taxi_days"] == 4
    assert summary["inactive_taxi_days"] == 2
    assert summary["source_trips"] == 5
    assert summary["panel_total_trips"] == 5

    panel = duckdb.query(
        f"SELECT * FROM read_parquet('{daily_parquet}') ORDER BY TAXI_ID, activity_date"
    ).df()
    p101 = panel.loc[panel["TAXI_ID"] == 101]
    assert list(p101["trip_count"]) == [2, 0, 1, 0]
    assert list(p101["is_active"]) == [True, False, True, False]

    p102 = panel.loc[panel["TAXI_ID"] == 102]
    assert len(p102) == 2  # Late joiner only starts on 2013-07-03
    assert str(p102["first_active_date"].iloc[0])[:10] == "2013-07-03"
    assert list(p102["trip_count"]) == [1, 1]


def test_build_daily_activity_panel_raises_when_missing_file(tmp_path: Path) -> None:
    """Missing clean trips parquet must raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        build_daily_activity_panel(
            clean_parquet_path=tmp_path / "missing.parquet",
            output_parquet_path=tmp_path / "out.parquet",
        )
