"""Raw data profiling, cleaning, and daily aggregation using DuckDB."""

import json
import logging
from pathlib import Path
from typing import Any

import duckdb

from src.config import (
    RAW_REQUIRED_COLUMNS,
    RAW_TRAIN_CSV,
    RESULTS_DIR,
    TAXI_DAILY_PARQUET,
    TRIPS_CLEAN_PARQUET,
)

logger = logging.getLogger(__name__)

DATA_QUALITY_REPORT_JSON: Path = RESULTS_DIR / "data_quality_report.json"


def profile_raw_data(
    raw_csv_path: Path = RAW_TRAIN_CSV,
    report_path: Path | None = DATA_QUALITY_REPORT_JSON,
) -> dict[str, Any]:
    """Profile raw UCI taxi CSV using DuckDB without loading the full file into RAM.

    Args:
        raw_csv_path: Path to the raw UCI taxi CSV file (e.g., Data/raw/train.csv).
        report_path: Optional JSON path to save the profiling report. Pass None to skip saving.

    Returns:
        Dictionary summarizing schema, row counts, duplicates, nulls, date range, and gaps.

    Raises:
        FileNotFoundError: If raw_csv_path does not exist.
        ValueError: If any required UCI column is missing from the CSV header.
    """
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_csv_path}")

    csv_literal = str(raw_csv_path.resolve()).replace("'", "''")
    # all_varchar=false lets DuckDB infer types; sample_size=-1 avoids schema errors on huge CSVs
    read_expr = f"read_csv_auto('{csv_literal}', header=true)"

    with duckdb.connect(database=":memory:") as con:
        # Force UTC so DATE boundaries never shift with the host machine's local timezone (+07:00)
        con.execute("SET TimeZone = 'UTC'")
        columns = [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {read_expr}").fetchall()]
        missing_cols = [col for col in RAW_REQUIRED_COLUMNS if col not in columns]
        if missing_cols:
            raise ValueError(f"Missing required UCI columns: {missing_cols}")

        # Single streaming pass in DuckDB: counts, duplicates, nulls, date span & calendar gaps
        stats_row = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT TRIP_ID) AS distinct_trip_ids,
                COUNT(DISTINCT TAXI_ID) AS distinct_taxi_ids,
                COUNT(*) FILTER (WHERE TAXI_ID IS NULL) AS null_taxi_id_rows,
                COUNT(*) FILTER (WHERE TIMESTAMP IS NULL) AS null_timestamp_rows,
                COUNT(*) FILTER (
                    WHERE LOWER(CAST(MISSING_DATA AS VARCHAR)) = 'true'
                ) AS missing_data_true_rows,
                MIN(to_timestamp(CAST(TIMESTAMP AS BIGINT)) AT TIME ZONE 'UTC') AS min_ts_utc,
                MAX(to_timestamp(CAST(TIMESTAMP AS BIGINT)) AT TIME ZONE 'UTC') AS max_ts_utc,
                COUNT(
                    DISTINCT CAST(
                        to_timestamp(CAST(TIMESTAMP AS BIGINT)) AT TIME ZONE 'UTC' AS DATE
                    )
                ) AS active_days
            FROM {read_expr}
            """
        ).fetchone()

    total_rows, distinct_trips, distinct_taxis = int(stats_row[0]), int(stats_row[1]), int(stats_row[2])
    min_ts, max_ts, active_days = stats_row[6], stats_row[7], int(stats_row[8])
    expected_days = (max_ts.date() - min_ts.date()).days + 1 if min_ts and max_ts else 0

    report: dict[str, Any] = {
        "source_file": str(raw_csv_path),
        "columns": columns,
        "total_rows": total_rows,
        "distinct_trip_ids": distinct_trips,
        "duplicate_trip_id_rows": total_rows - distinct_trips,
        "distinct_taxi_ids": distinct_taxis,
        "null_taxi_id_rows": int(stats_row[3]),
        "null_timestamp_rows": int(stats_row[4]),
        "missing_data_true_rows": int(stats_row[5]),
        "min_timestamp_utc": min_ts.isoformat() if min_ts else None,
        "max_timestamp_utc": max_ts.isoformat() if max_ts else None,
        "expected_calendar_days": expected_days,
        "distinct_active_days": active_days,
        "missing_calendar_days": expected_days - active_days,
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Saved data quality report to %s", report_path)

    return report


def clean_trips_data(
    raw_csv_path: Path = RAW_TRAIN_CSV,
    output_parquet_path: Path = TRIPS_CLEAN_PARQUET,
) -> dict[str, int | str]:
    """Clean raw UCI trips, deduplicate TRIP_IDs, extract GPS summaries, and save Parquet.

    Cleaning rules:
    1. Drop rows with missing/invalid TRIP_ID, TAXI_ID, or non-positive TIMESTAMP.
    2. Keep MISSING_DATA=True rows (flagged in `missing_data`) so active trip days are preserved.
    3. Deduplicate by TRIP_ID: prioritize `missing_data=False`, then longest `POLYLINE`.
    4. Extract `gps_points_count` (15s per point) and start/end coordinates, dropping raw POLYLINE.

    Args:
        raw_csv_path: Path to raw UCI CSV (`Data/raw/train.csv`).
        output_parquet_path: Destination path for cleaned Parquet (`Data/processed/trips_clean.parquet`).

    Returns:
        Reconciliation dictionary with `raw_rows`, `dropped_invalid_rows`,
        `dropped_duplicate_rows`, `clean_rows`, and `output_file`.
    """
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_csv_path}")

    csv_literal = str(raw_csv_path.resolve()).replace("'", "''")
    out_literal = str(output_parquet_path.resolve()).replace("'", "''")
    read_expr = f"read_csv_auto('{csv_literal}', header=true)"
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(database=":memory:") as con:
        con.execute("SET TimeZone = 'UTC'")
        columns = [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {read_expr}").fetchall()]
        missing_cols = [col for col in RAW_REQUIRED_COLUMNS if col not in columns]
        if missing_cols:
            raise ValueError(f"Missing required UCI columns: {missing_cols}")

        # Single CSV scan: extract lightweight GPS metrics and poly_len (drops 1.7GB POLYLINE text)
        con.execute(
            f"""
            CREATE TEMP TABLE staged_trips AS
            SELECT
                NULLIF(TRIM(CAST(TRIP_ID AS VARCHAR)), '') AS trip_id,
                TRY_CAST(TAXI_ID AS BIGINT) AS taxi_id,
                TRY_CAST(TIMESTAMP AS BIGINT) AS timestamp_unix,
                CAST(CALL_TYPE AS VARCHAR) AS call_type,
                TRY_CAST(ORIGIN_CALL AS BIGINT) AS origin_call,
                TRY_CAST(ORIGIN_STAND AS BIGINT) AS origin_stand,
                CAST(DAY_TYPE AS VARCHAR) AS day_type,
                -- Giữ lại chuyến có MISSING_DATA=True nhưng gắn cờ để bước tính tọa độ T02.2 lọc riêng
                COALESCE(LOWER(CAST(MISSING_DATA AS VARCHAR)) = 'true', FALSE) AS missing_data,
                -- Số dấu '[' trừ 1 = đúng số cặp tọa độ GPS (mỗi điểm cách nhau 15 giây; '[]' -> 0)
                CAST(GREATEST(
                    LENGTH(COALESCE(POLYLINE, ''))
                    - LENGTH(REPLACE(COALESCE(POLYLINE, ''), '[', '')) - 1,
                    0
                ) AS INTEGER) AS gps_points_count,
                TRY_CAST(NULLIF(regexp_extract(
                    COALESCE(POLYLINE, ''), '^\\s*\\[\\s*\\[\\s*(-?[0-9.]+)\\s*,\\s*(-?[0-9.]+)', 1
                ), '') AS DOUBLE) AS start_lon,
                TRY_CAST(NULLIF(regexp_extract(
                    COALESCE(POLYLINE, ''), '^\\s*\\[\\s*\\[\\s*(-?[0-9.]+)\\s*,\\s*(-?[0-9.]+)', 2
                ), '') AS DOUBLE) AS start_lat,
                TRY_CAST(NULLIF(regexp_extract(
                    COALESCE(POLYLINE, ''), '\\[\\s*(-?[0-9.]+)\\s*,\\s*(-?[0-9.]+)\\s*\\]\\s*\\]\\s*$', 1
                ), '') AS DOUBLE) AS end_lon,
                TRY_CAST(NULLIF(regexp_extract(
                    COALESCE(POLYLINE, ''), '\\[\\s*(-?[0-9.]+)\\s*,\\s*(-?[0-9.]+)\\s*\\]\\s*\\]\\s*$', 2
                ), '') AS DOUBLE) AS end_lat,
                LENGTH(COALESCE(POLYLINE, '')) AS poly_len
            FROM {read_expr}
            """
        )

        valid_where = "trip_id IS NOT NULL AND taxi_id IS NOT NULL AND timestamp_unix > 0"
        raw_rows, valid_rows = con.execute(
            f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {valid_where}) FROM staged_trips"
        ).fetchone()

        # Khử trùng TRIP_ID: ưu tiên bản ghi không lỗi GPS (missing_data ASC), rồi lộ trình dài nhất
        con.execute(
            f"""
            COPY (
                SELECT
                    trip_id AS TRIP_ID,
                    taxi_id AS TAXI_ID,
                    timestamp_unix AS TIMESTAMP,
                    to_timestamp(timestamp_unix) AT TIME ZONE 'UTC' AS trip_ts_utc,
                    CAST(to_timestamp(timestamp_unix) AT TIME ZONE 'UTC' AS DATE) AS trip_date,
                    call_type AS CALL_TYPE,
                    origin_call AS ORIGIN_CALL,
                    origin_stand AS ORIGIN_STAND,
                    day_type AS DAY_TYPE,
                    missing_data,
                    gps_points_count,
                    start_lon,
                    start_lat,
                    end_lon,
                    end_lat
                FROM staged_trips
                WHERE {valid_where}
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY trip_id
                    ORDER BY missing_data ASC, poly_len DESC
                ) = 1
                ORDER BY timestamp_unix ASC, taxi_id ASC
            ) TO '{out_literal}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        clean_rows = int(
            con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_literal}')").fetchone()[0]
        )

    summary: dict[str, int | str] = {
        "raw_rows": int(raw_rows),
        "dropped_invalid_rows": int(raw_rows) - int(valid_rows),
        "dropped_duplicate_rows": int(valid_rows) - clean_rows,
        "clean_rows": clean_rows,
        "output_file": str(output_parquet_path),
    }
    logger.info("Cleaned trips saved: %s", summary)
    return summary


def build_daily_activity_panel(
    clean_parquet_path: Path = TRIPS_CLEAN_PARQUET,
    output_parquet_path: Path = TAXI_DAILY_PARQUET,
) -> dict[str, int | str]:
    """Build a continuous daily activity panel per TAXI_ID and reconcile 100% of trips.

    Calendar grid rule:
    - Each TAXI_ID spans every calendar day from its own `first_active_date` (avoiding fake
      pre-onboarding inactivity for late joiners) through `global_max_date` of the dataset
      (preserving post-departure zero-trip days needed to detect Confirmed Churn).
    - Days without trips are explicitly filled with `trip_count = 0` and `is_active = False`.

    Args:
        clean_parquet_path: Path to cleaned trip-level Parquet (`trips_clean.parquet`).
        output_parquet_path: Destination path for daily panel (`taxi_daily.parquet`).

    Returns:
        Summary dictionary with row/day counts and 100% trip-count reconciliation numbers.

    Raises:
        FileNotFoundError: If `clean_parquet_path` does not exist.
        ValueError: If `clean_parquet_path` contains zero trips.
        RuntimeError: If `SUM(trip_count)` in the daily panel does not match source trip rows.
    """
    if not clean_parquet_path.exists():
        raise FileNotFoundError(f"Clean trips Parquet not found: {clean_parquet_path}")

    in_literal = str(clean_parquet_path.resolve()).replace("'", "''")
    out_literal = str(output_parquet_path.resolve()).replace("'", "''")
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(database=":memory:") as con:
        con.execute("SET TimeZone = 'UTC'")
        source_trips = int(
            con.execute(f"SELECT COUNT(*) FROM read_parquet('{in_literal}')").fetchone()[0]
        )
        if source_trips == 0:
            raise ValueError(f"Clean trips dataset is empty: {clean_parquet_path}")

        # Tạo lưới ngày liên tục từ ngày đầu tiên từng xe xuất hiện đến ngày cuối toàn bộ dữ liệu,
        # sau đó LEFT JOIN với số chuyến thực tế mỗi ngày (ngày nghỉ điền trip_count = 0).
        con.execute(
            f"""
            COPY (
                WITH daily_counts AS (
                    SELECT
                        TAXI_ID,
                        trip_date AS activity_date,
                        CAST(COUNT(*) AS INTEGER) AS trip_count
                    FROM read_parquet('{in_literal}')
                    GROUP BY TAXI_ID, trip_date
                ),
                taxi_bounds AS (
                    SELECT
                        TAXI_ID,
                        MIN(activity_date) AS first_active_date
                    FROM daily_counts
                    GROUP BY TAXI_ID
                ),
                global_bounds AS (
                    SELECT MAX(activity_date) AS global_max_date
                    FROM daily_counts
                ),
                taxi_calendar AS (
                    SELECT
                        b.TAXI_ID,
                        CAST(
                            UNNEST(
                                generate_series(
                                    b.first_active_date,
                                    g.global_max_date,
                                    INTERVAL 1 DAY
                                )
                            ) AS DATE
                        ) AS activity_date,
                        b.first_active_date
                    FROM taxi_bounds AS b
                    CROSS JOIN global_bounds AS g
                )
                SELECT
                    c.TAXI_ID,
                    c.activity_date,
                    c.first_active_date,
                    COALESCE(d.trip_count, 0) AS trip_count,
                    COALESCE(d.trip_count, 0) > 0 AS is_active
                FROM taxi_calendar AS c
                LEFT JOIN daily_counts AS d
                    ON c.TAXI_ID = d.TAXI_ID
                    AND c.activity_date = d.activity_date
                ORDER BY c.TAXI_ID ASC, c.activity_date ASC
            ) TO '{out_literal}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_panel_rows,
                COUNT(DISTINCT TAXI_ID) AS distinct_taxi_ids,
                COUNT(*) FILTER (WHERE is_active) AS active_taxi_days,
                COUNT(*) FILTER (WHERE NOT is_active) AS inactive_taxi_days,
                COALESCE(SUM(trip_count), 0) AS panel_total_trips
            FROM read_parquet('{out_literal}')
            """
        ).fetchone()

    panel_total_trips = int(stats[4])
    if panel_total_trips != source_trips:
        raise RuntimeError(
            f"Trip count mismatch: panel has {panel_total_trips} vs source {source_trips}."
        )

    summary: dict[str, int | str] = {
        "total_panel_rows": int(stats[0]),
        "distinct_taxi_ids": int(stats[1]),
        "active_taxi_days": int(stats[2]),
        "inactive_taxi_days": int(stats[3]),
        "source_trips": source_trips,
        "panel_total_trips": panel_total_trips,
        "output_file": str(output_parquet_path),
    }
    logger.info("Daily activity panel saved: %s", summary)
    return summary
