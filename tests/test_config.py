"""Unit tests for centralized configuration and invariants in src/config.py."""

import pytest

from src.config import (
    ACTIVE_MAX_INACTIVITY_DAYS,
    CONFIRMED_CHURN_DAYS,
    OBS_WINDOW_DAYS,
    PENDING_MIN_INACTIVITY_DAYS,
    PRED_WINDOW_DAYS,
    PROJECT_ROOT,
    PURGE_DAYS,
    RAW_REQUIRED_COLUMNS,
    RAW_TRAIN_CSV,
    validate_config,
)


def test_default_config_is_valid() -> None:
    """Default project constants should satisfy all invariants."""
    validate_config()
    assert OBS_WINDOW_DAYS == 30
    assert PRED_WINDOW_DAYS == 30
    assert PURGE_DAYS == 30
    assert ACTIVE_MAX_INACTIVITY_DAYS == 13
    assert PENDING_MIN_INACTIVITY_DAYS == 14
    assert CONFIRMED_CHURN_DAYS == 30
    assert len(RAW_REQUIRED_COLUMNS) == 9
    assert RAW_TRAIN_CSV == PROJECT_ROOT / "data" / "raw" / "train.csv"


def test_validate_config_rejects_non_positive_windows() -> None:
    """Zero or negative observation/prediction windows must raise ValueError."""
    with pytest.raises(ValueError, match="positive integers"):
        validate_config(obs_window_days=0)
    with pytest.raises(ValueError, match="positive integers"):
        validate_config(pred_window_days=-5)


def test_validate_config_rejects_short_purge_gap() -> None:
    """Boundary case: purge_days=29 < pred_window_days=30 allows leakage."""
    with pytest.raises(ValueError, match="purge_days"):
        validate_config(pred_window_days=30, purge_days=29)


def test_validate_config_rejects_invalid_churn_thresholds() -> None:
    """Boundary cases: pending <= 0 or pending >= confirmed must raise ValueError."""
    with pytest.raises(ValueError, match="Thresholds"):
        validate_config(pending_min_days=0, confirmed_days=30)
    with pytest.raises(ValueError, match="Thresholds"):
        validate_config(pending_min_days=30, confirmed_days=30)


def test_validate_config_rejects_invalid_k_values() -> None:
    """Empty or non-positive K_VALUES must raise ValueError."""
    with pytest.raises(ValueError, match="k_values"):
        validate_config(k_values=())
    with pytest.raises(ValueError, match="k_values"):
        validate_config(k_values=(10, 0, 50))
