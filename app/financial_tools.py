"""Deterministic financial calculations available to FinAgent."""


class ZeroEquityError(ValueError):
    """Raised when ROE cannot be calculated because equity is zero."""


def calculate_roe(net_income: float, equity: float) -> float:
    """Return ROE as a percentage: net income divided by equity times 100."""
    if equity == 0:
        raise ZeroEquityError("equity must not be zero")

    return net_income / equity * 100
