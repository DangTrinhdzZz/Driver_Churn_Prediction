"""Centralized configuration and business constants for Driver Churn Prediction."""

from pathlib import Path

# Project directory paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
DATA_FEATURES_DIR: Path = DATA_DIR / "features"
MODELS_DIR: Path = PROJECT_ROOT / "models"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = PROJECT_ROOT / "figures"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

# Standard dataset file paths
RAW_TRAIN_CSV: Path = DATA_RAW_DIR / "train.csv"
TRIPS_CLEAN_PARQUET: Path = DATA_PROCESSED_DIR / "trips_clean.parquet"
TAXI_DAILY_PARQUET: Path = DATA_PROCESSED_DIR / "taxi_daily.parquet"
LABELED_SNAPSHOTS_PARQUET: Path = DATA_PROCESSED_DIR / "labeled_snapshots.parquet"
FEATURE_MATRIX_PARQUET: Path = DATA_FEATURES_DIR / "feature_matrix.parquet"
TEST_PREDICTIONS_CSV: Path = RESULTS_DIR / "test_predictions.csv"

# Raw UCI Porto Taxi (Dataset 339) schema
RAW_REQUIRED_COLUMNS: tuple[str, ...] = (
    "TRIP_ID",
    "CALL_TYPE",
    "ORIGIN_CALL",
    "ORIGIN_STAND",
    "TAXI_ID",
    "TIMESTAMP",
    "DAY_TYPE",
    "MISSING_DATA",
    "POLYLINE",
)

# Immutable churn business constants (Guardrail #1)
OBS_WINDOW_DAYS: int = 30
PRED_WINDOW_DAYS: int = 30
PURGE_DAYS: int = 30
ACTIVE_MAX_INACTIVITY_DAYS: int = 13
PENDING_MIN_INACTIVITY_DAYS: int = 14
CONFIRMED_CHURN_DAYS: int = 30
FEATURE_WINDOWS: tuple[int, ...] = (7, 14, 30)

# Feature group prefixes for Ablation Study
FEATURE_GROUP_PREFIXES: dict[str, str] = {
    "trip_activity": "act_",
    "recency_inactivity": "rec_",
    "temporal_behavior": "tmp_",
    "behavioral_stability": "stb_",
    "trip_performance": "prf_",
    "spatial_behavior": "spa_",
}

# Reproducibility & evaluation defaults
RANDOM_SEED: int = 42
K_VALUES: tuple[int, ...] = (10, 20, 50)

# Snapshot sampling rules (T01.4):
# - SNAPSHOT_STEP_DAYS: khoảng cách ngày giữa 2 lần chốt danh sách dự đoán (7 = hàng tuần)
# - ELIGIBLE_SNAPSHOT_STATUSES: chỉ dự đoán cho xe chưa rơi vào Confirmed Churn tại mốc quan sát
SNAPSHOT_STEP_DAYS: int = 7
ELIGIBLE_SNAPSHOT_STATUSES: tuple[str, ...] = ("active", "pending")


def validate_config(
    obs_window_days: int = OBS_WINDOW_DAYS,
    pred_window_days: int = PRED_WINDOW_DAYS,
    purge_days: int = PURGE_DAYS,
    pending_min_days: int = PENDING_MIN_INACTIVITY_DAYS,
    confirmed_days: int = CONFIRMED_CHURN_DAYS,
    k_values: tuple[int, ...] = K_VALUES,
) -> None:
    """Validate core temporal window, churn threshold, and evaluation invariants.

    Args:
        obs_window_days: Lookback window length in days for feature calculation.
        pred_window_days: Lookahead window length in days for churn labeling.
        purge_days: Temporal embargo gap in days between train/val/test splits.
        pending_min_days: Minimum consecutive inactive days for Pending Churn.
        confirmed_days: Minimum consecutive inactive days for Confirmed Churn.
        k_values: Positive top-K cutoffs for Precision@K and Recall@K.

    Raises:
        ValueError: If any window, threshold, or top-K invariant is violated.
    """
    if obs_window_days <= 0 or pred_window_days <= 0:
        raise ValueError("Observation and prediction windows must be positive integers.")
    if purge_days < pred_window_days:
        raise ValueError(
            f"purge_days ({purge_days}) must be >= pred_window_days ({pred_window_days}) "
            "to prevent target leakage across temporal splits."
        )
    if not (0 < pending_min_days < confirmed_days):
        raise ValueError(
            f"Thresholds must satisfy 0 < pending_min_days ({pending_min_days}) "
            f"< confirmed_days ({confirmed_days})."
        )
    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError("k_values must be a non-empty sequence of positive integers.")
