"""Unit tests for deterministic financial calculations."""

import pytest

from app.financial_tools import ZeroEquityError, calculate_roe


def test_calculate_roe_returns_percentage() -> None:
    assert calculate_roe(net_income=20, equity=100) == 20.0
    assert calculate_roe(net_income=12.5, equity=50) == 25.0


def test_calculate_roe_preserves_meaningful_negative_values() -> None:
    assert calculate_roe(net_income=-10, equity=100) == -10.0
    assert calculate_roe(net_income=10, equity=-100) == -10.0


def test_calculate_roe_rejects_zero_equity() -> None:
    with pytest.raises(ZeroEquityError, match="equity must not be zero"):
        calculate_roe(net_income=10, equity=0)
