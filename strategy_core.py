"""
strategy_core.py - shared calculation engine for the 60/30/10 strategy.

The SAME code is embedded verbatim in the Colab notebook, so the notebook and the
Streamlit app produce identical numbers for identical assumptions.

Conventions (aligned with the Financial Modeling lectures; references are to the course notes)
-----------------------------------------------------------------------------------------------
* Data: yf.download(..., interval='1mo', auto_adjust=True) -> adjusted (total-return) month-end
  closes, as in the Lecture 3/4 portfolio notebooks. Daily data are used only as a robustness check.
* Returns: simple returns R_t = P_t / P_{t-1} - 1. The portfolio return R_p,t = sum_i w_i,t R_i,t is
  exact for simple returns (L4 formula sheet); cumulative value = prod(1 + R_t). Log returns
  ln(1 + R) are reported as a robustness check.
* Rebalancing: weights drift between rebalancing dates and are reset to target at the close of the
  last month of each quarter (L3 Sec. 3.3 worked example; L4 Ch. 8 "hidden assumption": applying
  fixed weights every period = rebalancing every period). With freq='M' the engine reduces exactly to
  the class formula np.dot(w, R.T).
* Timing (no look-ahead): weights for period t are fixed at the close of t-1 (L4 Ch. 5, lag-1 /
  market-on-close convention). The rebalancing rule is calendar-based, so it uses no price signal.
* Transaction costs: proportional, c x |change in position| (L4 Ch. 7); with several assets the change
  in position is the turnover sum_i |w_target - w_drift|. Net return = (1 + R)(1 - c x turnover) - 1.
* Risk-free: 3-month T-bill (FRED TB3MS via the CSV URL, L3 Sec. 2.13; Yahoo ^IRX as fallback),
  % p.a. -> per period by dividing by 12 (monthly) or 252 (daily), as in L4 Sec. 3.5
  (rf = 0.02 / 12); lagged one period (the rate known when the period starts).
* Annualisation (L4 formula sheet): mean x 12, volatility x sqrt(12), Sharpe and IR x sqrt(12),
  alpha x 12 (x 1200 for %). Beta is NOT annualised.
* CAPM alpha/beta vs the market (S&P 500 total-return index ^SP500TR, as in L3/L4) on EXCESS returns:
  beta = Cov(R_p - r_f, R_m - r_f) / Var(R_m - r_f), alpha = mean(R_p - r_f) - beta mean(R_m - r_f).
* Information ratio vs the strategy benchmark (60/40): IR = mean(R_p - R_b) / std(R_p - R_b),
  annualised x sqrt(12) (L4 Sec. 3.3). Tracking error = R_p - R_b; tracking-error risk = its std.
* Drawdown (L4 Sec. 3.4): HWM_t = max_{s<=t} V_s, DD_t = V_t / HWM_t - 1, MaxDD = min DD_t.
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = {"1mo": 12, "1d": 252}
MARKET_TICKER = "^SP500TR"
RF_TICKER = "^IRX"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
REBALANCE_FREQS = {"none": "Buy-and-hold (never)", "M": "Monthly",
                   "Q": "Quarterly", "A": "Annually"}


# --------------------------------------------------------------------------- data
def _close_frame(raw: pd.DataFrame, tickers) -> pd.DataFrame:
    """Extract the (adjusted) Close panel from a yfinance download, any layout."""
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        px = raw["Close"] if "Close" in lvl0 else raw.xs("Close", axis=1, level=1)
    else:
        px = raw[["Close"]].rename(columns={"Close": tickers[0]})
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    px = px.copy()
    px.index = pd.to_datetime(px.index).tz_localize(None)   # remove time zones so series align
    return px.sort_index()


def download_prices(tickers, start: str, end: str, interval: str = "1mo",
                    retries: int = 3) -> pd.DataFrame:
    """Adjusted close prices from Yahoo Finance (yfinance). NOTE: `end` is exclusive."""
    import yfinance as yf
    tickers = list(tickers)
    last_err = None
    for attempt in range(retries):
        try:
            raw = yf.download(tickers, start=start, end=end, interval=interval,
                              auto_adjust=True, progress=False, threads=False)
            px = _close_frame(raw, tickers)
            missing = [t for t in tickers if t not in px.columns or px[t].dropna().empty]
            if missing:
                raise ValueError(f"No data returned for {missing}")
            return px[tickers]
        except Exception as e:  # network hiccups / Yahoo rate limits
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Price download failed after {retries} attempts: {last_err}")


def download_risk_free(start: str, end: str, interval: str = "1mo") -> pd.Series:
    """Annualised 3-month T-bill yield in DECIMAL. FRED (TB3MS monthly / DTB3 daily) read
    directly from its CSV URL (no API key); Yahoo ^IRX as fallback."""
    series = "TB3MS" if interval == "1mo" else "DTB3"
    try:
        fred = pd.read_csv(FRED_CSV.format(series=series))
        fred.columns = ["date", "value"]
        fred["date"] = pd.to_datetime(fred["date"])
        fred["value"] = pd.to_numeric(fred["value"], errors="coerce")   # FRED marks gaps with '.'
        y = fred.set_index("date")["value"].loc[start:end].dropna() / 100.0
        if y.empty:
            raise ValueError("empty FRED series")
        y.attrs["source"] = f"FRED {series} (3-month Treasury bill, secondary market)"
    except Exception:
        y = download_prices([RF_TICKER], start, end, interval)[RF_TICKER].dropna() / 100.0
        y.attrs["source"] = "Yahoo Finance ^IRX (13-week Treasury bill yield)"
    y.name = "rf_annual"
    return y


def periodic_rf(rf_annual: pd.Series, index: pd.DatetimeIndex, periods: int = 12) -> pd.Series:
    """Per-period risk-free rate on `index`: annual yield / periods (course convention,
    e.g. rf = 0.02 / 12), using the yield known at the START of each period (lag one period)."""
    y = rf_annual.reindex(rf_annual.index.union(index)).sort_index().ffill()
    y = y.shift(1).reindex(index).bfill()
    return (y / periods).rename("rf")


def four_checks(px: pd.DataFrame) -> Dict[str, object]:
    """The course's four checks on every download (L3 Sec. 2.1/2.7): shape, date range,
    missing values per column (the plot is drawn in the notebook)."""
    return {"shape": px.shape, "first date": str(px.index.min().date()),
            "last date": str(px.index.max().date()),
            "missing values per column": px.isna().sum().to_dict()}


def clean_prices(px: pd.DataFrame, inception: str, end: str):
    """Restrict to [inception, end]. Missing prices are NOT silently dropped (dropping a month
    in the middle would create a return between non-consecutive months, L3 Ex. 3.3): the
    function fails loudly instead. Returns (prices, data-quality report)."""
    win = px.loc[inception:end]
    ind_na = win.isna().sum()
    report = {"first_valid": {c: str(px[c].first_valid_index().date()) for c in px},
              "missing_in_window": ind_na.to_dict(), "rows": int(len(win))}
    if ind_na.sum() > 0:
        raise ValueError(f"Missing prices inside the sample window: {ind_na[ind_na > 0].to_dict()}."
                         " Inspect them before deciding how to treat them.")
    rets = win.pct_change().dropna()
    report["max_abs_return"] = rets.abs().max().round(4).to_dict()
    report["non_positive_prices"] = int((win <= 0).sum().sum())
    return win, report


# ------------------------------------------------------------------- backtest
def rebalance_flags(index: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """True on the LAST observation of each month/quarter/year in `index`.
    Calendar membership is known in advance, so this is not look-ahead."""
    if freq == "none":
        return np.zeros(len(index), dtype=bool)
    code = {"M": "M", "Q": "Q", "A": "Y"}[freq]
    per = index.to_period(code)
    nxt = np.append(per[1:].asi8, -1)
    flags = per.asi8 != nxt
    flags[-1] = False                   # no trade on the final observation (no future return)
    return flags


def backtest(returns: pd.DataFrame, weights: Dict[str, float], freq: str = "Q",
             cost_bps: float = 0.0) -> Dict[str, pd.Series]:
    """Drifting-weight backtest with periodic rebalancing to target weights.

    returns : DataFrame of simple asset returns (row t = close t-1 -> close t)
    weights : target weights, long-only, summing to 1
    """
    cols = list(weights.keys())
    w_tgt = np.array([weights[c] for c in cols], dtype=float)
    if np.any(w_tgt < -1e-12):
        raise ValueError("Weights must be non-negative (long-only).")
    if not np.isclose(w_tgt.sum(), 1.0, atol=1e-9):      # never compare floats with ==
        raise ValueError(f"Weights must sum to 1, got {w_tgt.sum():.6f}")
    R = returns[cols].to_numpy(dtype=float)
    T, n = R.shape
    flags = rebalance_flags(returns.index, freq)
    c = cost_bps / 1e4

    gross = np.empty(T); net = np.empty(T); turnover = np.zeros(T)
    w_start = np.empty((T, n))
    w = w_tgt.copy()
    for t in range(T):
        w_start[t] = w                          # weights known at the close of t-1
        rp = float(w @ R[t])                    # R_p,t = sum_i w_i R_i,t
        gross[t] = rp
        w_drift = w * (1.0 + R[t]) / (1.0 + rp) # weights after prices move (L3 Sec. 3.3)
        if flags[t]:
            turnover[t] = np.abs(w_tgt - w_drift).sum()
            net[t] = (1.0 + rp) * (1.0 - c * turnover[t]) - 1.0
            w = w_tgt.copy()
        else:
            net[t] = rp
            w = w_drift
    idx = returns.index
    return {
        "returns": pd.Series(net, idx, name="net"),
        "gross_returns": pd.Series(gross, idx, name="gross"),
        "weights": pd.DataFrame(w_start, idx, cols),
        "turnover": pd.Series(turnover, idx, name="turnover"),
        "rebalance_days": pd.Series(flags, idx, name="rebalance"),
    }


# -------------------------------------------------------------------- metrics
def wealth_index(r: pd.Series, start_date=None, start_value: float = 1.0) -> pd.Series:
    """Value of 1 invested at inception: prod(1 + R_t); the first point equals 1."""
    first = pd.Timestamp(start_date) if start_date is not None else r.index[0] - pd.Timedelta(days=1)
    w = start_value * (1.0 + r).cumprod()
    return pd.concat([pd.Series([start_value], [first]), w]).rename(r.name)


def drawdown(r: pd.Series) -> pd.Series:
    """DD_t = V_t / HWM_t - 1 (<= 0), HWM_t = running maximum (the initial 1 counts)."""
    v = (1.0 + r).cumprod()
    hwm = np.maximum(v.cummax(), 1.0)
    return (v / hwm - 1.0).rename("drawdown")


def capm_alpha_beta(r: pd.Series, m: pd.Series, rf: pd.Series):
    """Class formulas on excess returns: beta = Cov/Var, alpha = mean - beta mean (per period).
    Also returns the OLS t-statistic of alpha, R^2 and the residual st. dev. sigma(eps)."""
    df = pd.concat({"r": r - rf, "m": m - rf}, axis=1).dropna()
    beta = df["r"].cov(df["m"]) / df["m"].var()
    alpha = df["r"].mean() - beta * df["m"].mean()
    eps = df["r"] - alpha - beta * df["m"]
    n = len(df)
    s2 = (eps ** 2).sum() / (n - 2)
    se_alpha = np.sqrt(s2 * (1.0 / n + df["m"].mean() ** 2 / ((df["m"] - df["m"].mean()) ** 2).sum()))
    r2 = 1 - (eps ** 2).sum() / ((df["r"] - df["r"].mean()) ** 2).sum()
    t_alpha = alpha / se_alpha if se_alpha > 1e-15 else np.nan   # undefined for a series vs itself
    return alpha, beta, t_alpha, r2, eps.std(ddof=1)


def performance_stats(r: pd.Series, rf: pd.Series, bench: Optional[pd.Series] = None,
                      market: Optional[pd.Series] = None, periods: int = 12) -> Dict[str, float]:
    """All reported measures for simple return series r (same frequency as rf, bench, market)."""
    df = pd.concat({"r": r, "rf": rf}, axis=1)
    if bench is not None:
        df["b"] = bench
    if market is not None:
        df["m"] = market
    df = df.dropna()
    ex = df["r"] - df["rf"]
    out = {
        "Annualised average return": df["r"].mean() * periods,
        "CAGR (geometric)": (1 + df["r"]).prod() ** (periods / len(df)) - 1,
        "Annualised volatility": df["r"].std(ddof=1) * np.sqrt(periods),
        "Sharpe ratio": ex.mean() / ex.std(ddof=1) * np.sqrt(periods),
        "Cumulative return": (1 + df["r"]).prod() - 1,
        "Maximum drawdown": float(drawdown(df["r"]).min()),
        "Average risk-free rate (ann.)": df["rf"].mean() * periods,
    }
    if market is not None:
        a, b, ta, r2, s_eps = capm_alpha_beta(df["r"], df["m"], df["rf"])
        out.update({
            "Alpha vs market (ann.)": a * periods,
            "Alpha t-stat": ta,
            "Beta vs market": b,
            "R-squared vs market": r2,
            "Appraisal ratio α/σ(ε) (ann.)": (a * periods) / (s_eps * np.sqrt(periods)) if s_eps > 1e-12 else np.nan,
        })
    if bench is not None:
        a_b, b_b, _, _, _ = capm_alpha_beta(df["r"], df["b"], df["rf"])
        te = df["r"] - df["b"]                       # tracking error (series)
        te_risk = te.std(ddof=1) * np.sqrt(periods)  # tracking-error risk
        out.update({
            "Alpha vs benchmark (ann.)": a_b * periods,
            "Beta vs benchmark": b_b,
            "Tracking-error risk (ann.)": te_risk,
            "Information ratio": (te.mean() * periods / te_risk) if te_risk > 1e-12 else np.nan,
        })
    return out


def rolling_alpha_beta(r: pd.Series, m: pd.Series, rf: pd.Series, window: int = 60):
    """Rolling CAPM beta and alpha (per period) on excess returns, as in the L3/L4 notebook
    (p.rolling(window).cov(s) / s.rolling(window).var()), with the risk-free rate added."""
    p, s = r - rf, m - rf
    beta = p.rolling(window).cov(s) / s.rolling(window).var()
    alpha = p.rolling(window).mean() - beta * s.rolling(window).mean()
    return alpha, beta


def rolling_sharpe(r: pd.Series, rf: pd.Series, window: int = 60, periods: int = 12) -> pd.Series:
    ex = r - rf
    return ex.rolling(window).mean() / ex.rolling(window).std() * np.sqrt(periods)


def to_monthly(r: pd.Series) -> pd.Series:
    """Compound higher-frequency simple returns into calendar-month returns."""
    return (1 + r).resample("ME").prod() - 1


def calendar_year_returns(frame: pd.DataFrame) -> pd.DataFrame:
    return (1 + frame).groupby(frame.index.year).prod() - 1


def run_strategy(prices: pd.DataFrame, rf_annual: pd.Series, weights: Dict[str, float],
                 bench_weights: Dict[str, float], market: Optional[pd.Series] = None,
                 freq: str = "Q", cost_bps: float = 5.0, periods: int = 12,
                 start=None, end=None):
    """One-call pipeline used by both the notebook and the app.
    prices: asset prices (incl. the inception row); market: market index PRICE series."""
    px = prices.loc[start:end] if (start is not None or end is not None) else prices
    rets = px.pct_change().dropna()
    rf = periodic_rf(rf_annual, rets.index, periods)
    mkt = None
    if market is not None:
        mkt = market.reindex(px.index).pct_change().reindex(rets.index).rename("market")
    port = backtest(rets, weights, freq, cost_bps)
    bench = backtest(rets, bench_weights, freq, cost_bps)
    stats = pd.DataFrame({
        "Strategy": performance_stats(port["returns"], rf, bench["returns"], mkt, periods),
        "Benchmark": performance_stats(bench["returns"], rf, bench["returns"], mkt, periods),
    })
    return {"asset_returns": rets, "rf": rf, "market": mkt, "port": port, "bench": bench,
            "stats": stats}
