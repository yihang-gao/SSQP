"""Compounded evaluation of portfolios rebalanced daily to monthly target weights.

Return inputs and cumulative_return are percentages (1 means 1%). Drawdown is
a fraction (0.1 means 10%). Risk ratios use monthly excess returns, with the
monthly risk-free return also serving as the Sortino minimum acceptable return.
"""

import numpy as np


def _return_vector(values, name):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("{} must be a nonempty, finite one-dimensional series.".format(name))
    return values


def wealth_path(returns):
    """Return compounded wealth starting at 1, including the initial value."""
    returns = _return_vector(returns, "Returns")
    if np.any(returns <= -100.0):
        raise ValueError("A return at or below -100% exhausts equity; this backtest cannot continue.")
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        path = np.concatenate(([1.0], np.cumprod(1.0 + returns / 100.0)))
    if np.any(path <= 0.0):
        raise ValueError("Compounded wealth underflowed to zero.")
    return path


def portfolio_returns(asset_returns, bounds, weights):
    """Return (daily, monthly) percentage returns for consecutive test months.

    Each day's portfolio return is the weighted sum of that day's asset
    returns. Compound these portfolio returns over time, not across assets.
    Weights are reset to the month's target every day; trading and borrowing
    costs are not included. Training data before bounds[0] are excluded.
    """
    asset_returns = np.asarray(asset_returns, dtype=float)
    weights = np.asarray(weights, dtype=float)
    bounds = np.asarray(bounds)
    if asset_returns.ndim != 2 or weights.ndim != 2 or len(weights) == 0:
        raise ValueError("Asset returns and weights must be nonempty two-dimensional arrays.")
    if asset_returns.shape[1] != weights.shape[1] or not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be finite and match the number of assets.")
    if bounds.ndim != 1 or not np.issubdtype(bounds.dtype, np.integer):
        raise ValueError("Month boundaries must be a one-dimensional integer array.")
    if len(bounds) < len(weights) + 1:
        raise ValueError("Each weight vector needs a start and end boundary.")
    used_bounds = bounds[:len(weights) + 1]
    if (used_bounds[0] < 0 or used_bounds[-1] > len(asset_returns)
            or np.any(np.diff(used_bounds) <= 0)):
        raise ValueError("Month boundaries must define nonempty consecutive blocks within the data.")

    daily_blocks = []
    monthly = np.empty(len(weights))
    for i, x in enumerate(weights):
        block = asset_returns[used_bounds[i]:used_bounds[i + 1]]
        daily = block @ x
        monthly[i] = 100.0 * (wealth_path(daily)[-1] - 1.0)
        daily_blocks.append(daily)
    return np.concatenate(daily_blocks), monthly


def monthly_returns(asset_returns, bounds, weights):
    """Return compounded monthly percentage returns."""
    return portfolio_returns(asset_returns, bounds, weights)[1]


def portfolio_metrics(monthly, rf, daily=None):
    """Evaluate compounded returns and monthly risk ratios.

    With daily supplied, drawdown uses the daily wealth path; otherwise it
    uses month-end wealth. Both paths include initial wealth. Sharpe uses
    sample standard deviation (ddof=1). Sortino uses the root mean squared
    shortfall below RF. Both ratios use the conventional
    sqrt(12) monthly-to-annual scaling.
    A ratio with zero risk denominator is undefined and is reported as NaN.
    """
    monthly = _return_vector(monthly, "Monthly returns")
    rf = _return_vector(rf, "Monthly RF")
    if monthly.shape != rf.shape:
        raise ValueError("Monthly portfolio returns and RF must have the same length.")

    monthly_path = wealth_path(monthly)
    path = monthly_path if daily is None else wealth_path(daily)
    if not np.isclose(path[-1], monthly_path[-1], rtol=1e-10, atol=1e-12):
        raise ValueError("Daily and monthly compounded returns must cover the same investment path.")
    running_peak = np.maximum.accumulate(path)
    max_drawdown = np.max(1.0 - path / running_peak)

    excess = (monthly - rf) / 100.0
    mean_excess = np.mean(excess)
    std_excess = np.std(excess, ddof=1) if len(excess) > 1 and np.ptp(excess) > 0.0 else 0.0
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    annual_scale = np.sqrt(12.0)
    return {
        "cumulative_return": float(100.0 * (monthly_path[-1] - 1.0)),
        "max_drawdown": float(max_drawdown),
        "sharpe": float(annual_scale * mean_excess / std_excess) if std_excess > 0.0 else float("nan"),
        "sortino": float(annual_scale * mean_excess / downside) if downside > 0.0 else float("nan"),
    }
