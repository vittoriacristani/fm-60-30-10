"""
strategy_core.py - calculation engine for the 60/30/10 strategy.

The same code is used in the Colab notebook (Section 2) and in the Streamlit app,
so both give identical numbers for identical assumptions.
Lines marked "# CHECK:" are extra safety checks that were not part of the lecture code.
"""
import time

import numpy as np
import pandas as pd

MARKET_TICKER = "^SP500TR"      # S&P 500 total-return index (market for CAPM)
RF_TICKER = "^IRX"              # 13-week T-bill yield on Yahoo (fallback for the risk-free rate)
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
REBALANCE_FREQS = {"none": "Buy-and-hold (never)", "M": "Monthly", "Q": "Quarterly", "A": "Annually"}


# ============================== 1. DATA ==============================

def download_prices(tickers, start, end, interval="1mo"):
    """Adjusted close prices from Yahoo Finance. Note: `end` is excluded."""
    import yfinance as yf
    tickers = list(tickers)
    for attempt in range(3):                       # CHECK: retry up to 3 times if Yahoo refuses the request
        try:
            px = yf.download(tickers, start=start, end=end, interval=interval,
                             auto_adjust=True, progress=False, threads=False)["Close"]
            if isinstance(px, pd.Series):          # CHECK: older yfinance returns a Series for one ticker
                px = px.to_frame(tickers[0])
            px.index = pd.to_datetime(px.index).tz_localize(None)   # remove time zones so dates align
            if px.dropna(how="all").empty or not all(t in px for t in tickers):  # CHECK: no data returned
                raise ValueError(f"No data returned for {tickers}")
            return px[tickers].sort_index()
        except Exception as e:
            error = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Price download failed after 3 attempts: {error}")


def download_risk_free(start, end, interval="1mo"):
    """3-month T-bill yield in decimals (e.g. 0.05), from FRED (no API key needed)."""
    series = "TB3MS" if interval == "1mo" else "DTB3"   # monthly or daily series
    try:
        fred = pd.read_csv(FRED_URL + series)
        fred.columns = ["date", "value"]
        fred["date"] = pd.to_datetime(fred["date"])
        fred["value"] = pd.to_numeric(fred["value"], errors="coerce")   # FRED writes missing values as '.'
        rf = fred.set_index("date")["value"].loc[start:end].dropna() / 100
        if rf.empty:
            raise ValueError("empty FRED series")
        rf.attrs["source"] = f"FRED {series} (3-month Treasury bill, secondary market)"
    except Exception:                              # CHECK: if FRED fails, use Yahoo ^IRX instead
        rf = download_prices([RF_TICKER], start, end, interval)[RF_TICKER].dropna() / 100
        rf.attrs["source"] = "Yahoo Finance ^IRX (13-week Treasury bill yield)"
    rf.name = "rf_annual"
    return rf


def periodic_rf(rf_annual, index, periods=12):
    """Risk-free rate per period: annual yield / 12 (as in class: rf = 0.02 / 12),
    using the yield known at the START of each period (previous observation)."""
    y = rf_annual.reindex(rf_annual.index.union(index)).sort_index().ffill()
    y = y.shift(1).reindex(index).bfill()          # shift(1): use last month's yield, no look-ahead
    return (y / periods).rename("rf")


# ============================== 2. BACKTEST ==============================

def rebalance_flags(index, freq):
    """True on the last observation of each month / quarter / year (the rebalancing dates)."""
    if freq == "none":
        return np.zeros(len(index), dtype=bool)
    period = pd.Series(index.to_period({"M": "M", "Q": "Q", "A": "Y"}[freq]))
    flags = (period != period.shift(-1)).to_numpy().copy()   # the next date is in a new period
    flags[-1] = False                                  # no trade on the last date (no future return)
    return flags


def backtest(returns, weights, freq="Q", cost_bps=0.0):
    """Portfolio with weights that drift with prices and are reset to target on rebalancing dates.
    With freq='M' (and monthly data) this equals the class formula np.dot(w, R.T)."""
    tickers = list(weights)
    w_target = np.array([weights[t] for t in tickers])
    if not np.isclose(w_target.sum(), 1) or (w_target < 0).any():   # CHECK: weights >= 0, sum to 1
        raise ValueError("Weights must be non-negative and sum to 1")
    R = returns[tickers].to_numpy()
    rebalance = rebalance_flags(returns.index, freq)
    c = cost_bps / 10_000

    w = w_target.copy()                            # weights at the start of the first period
    gross, net, turnover, w_hist = [], [], [], []
    for t in range(len(R)):
        w_hist.append(w)
        rp = w @ R[t]                              # portfolio return: R_p = sum(w_i * R_i)
        w_end = w * (1 + R[t]) / (1 + rp)          # weights drift with prices (Lecture 3, EDP/CTT example)
        if rebalance[t]:
            to = np.abs(w_target - w_end).sum()    # turnover = |change in position|
            net.append((1 + rp) * (1 - c * to) - 1)   # transaction cost: c x |change in position| (Lecture 4)
            w = w_target.copy()
        else:
            to = 0.0
            net.append(rp)
            w = w_end
        gross.append(rp)
        turnover.append(to)

    idx = returns.index
    return {"returns": pd.Series(net, idx, name="net"),
            "gross_returns": pd.Series(gross, idx, name="gross"),
            "weights": pd.DataFrame(w_hist, idx, tickers),
            "turnover": pd.Series(turnover, idx, name="turnover"),
            "rebalance_days": pd.Series(rebalance, idx, name="rebalance")}


# ============================== 3. PERFORMANCE MEASURES ==============================

def wealth_index(r, start_date=None):
    """Value of 1 USD invested: (1 + R).cumprod(), starting at 1."""
    start = pd.Timestamp(start_date) if start_date is not None else r.index[0] - pd.Timedelta(days=1)
    return pd.concat([pd.Series([1.0], [start]), (1 + r).cumprod()]).rename(r.name)


def drawdown(r):
    """Drawdown = V / HWM - 1, with HWM = running maximum (high-water mark, Lecture 4)."""
    wealth = (1 + r).cumprod()
    hwm = wealth.cummax().clip(lower=1)            # the starting value 1 counts as the first peak
    return (wealth / hwm - 1).rename("drawdown")


def capm_alpha_beta(r, m, rf):
    """CAPM on excess returns, as in class: beta = Cov / Var, alpha = mean - beta * mean."""
    df = pd.concat({"p": r - rf, "m": m - rf}, axis=1).dropna()
    p, s = df["p"], df["m"]
    beta = p.cov(s) / s.var()
    alpha = p.mean() - beta * s.mean()
    # CHECK: t-statistic of alpha and R-squared (standard OLS formulas, not covered in class)
    eps = p - alpha - beta * s
    n = len(df)
    se_alpha = np.sqrt((eps ** 2).sum() / (n - 2) * (1 / n + s.mean() ** 2 / ((s - s.mean()) ** 2).sum()))
    t_alpha = alpha / se_alpha if se_alpha > 1e-15 else np.nan
    r2 = 1 - (eps ** 2).sum() / ((p - p.mean()) ** 2).sum()
    return alpha, beta, t_alpha, r2


def performance_stats(r, rf, bench=None, market=None, periods=12):
    """All performance measures. Annualisation as in class: mean x 12, std x sqrt(12)."""
    df = pd.concat({"r": r, "rf": rf}, axis=1)
    if bench is not None:
        df["b"] = bench
    if market is not None:
        df["m"] = market
    df = df.dropna()
    excess = df["r"] - df["rf"]

    out = {"Annualised average return": df["r"].mean() * periods,
           "CAGR (geometric)": (1 + df["r"]).prod() ** (periods / len(df)) - 1,
           "Annualised volatility": df["r"].std() * np.sqrt(periods),
           "Sharpe ratio": excess.mean() / excess.std() * np.sqrt(periods),
           "Cumulative return": (1 + df["r"]).prod() - 1,
           "Maximum drawdown": drawdown(df["r"]).min(),
           "Average risk-free rate (ann.)": df["rf"].mean() * periods}

    if market is not None:                         # CAPM alpha and beta vs the market
        alpha, beta, t_alpha, r2 = capm_alpha_beta(df["r"], df["m"], df["rf"])
        out["Alpha vs market (ann.)"] = alpha * periods
        out["Alpha t-stat"] = t_alpha
        out["Beta vs market"] = beta              # beta is NOT annualised
        out["R-squared vs market"] = r2

    if bench is not None:                          # information ratio vs the 60/40 benchmark
        alpha_b, beta_b, *_ = capm_alpha_beta(df["r"], df["b"], df["rf"])
        te = df["r"] - df["b"]                     # tracking error (series)
        te_risk = te.std() * np.sqrt(periods)      # tracking-error risk
        out["Alpha vs benchmark (ann.)"] = alpha_b * periods
        out["Beta vs benchmark"] = beta_b
        out["Tracking-error risk (ann.)"] = te_risk
        out["Information ratio"] = te.mean() * periods / te_risk if te_risk > 1e-12 else np.nan
    return out


def rolling_alpha_beta(r, m, rf, window=60):
    """Rolling CAPM beta and alpha, as in the class notebook: rolling cov / rolling var."""
    p, s = r - rf, m - rf
    beta = p.rolling(window).cov(s) / s.rolling(window).var()
    alpha = p.rolling(window).mean() - beta * s.rolling(window).mean()
    return alpha, beta


def rolling_sharpe(r, rf, window=60, periods=12):
    excess = r - rf
    return excess.rolling(window).mean() / excess.rolling(window).std() * np.sqrt(periods)


def calendar_year_returns(frame):
    return (1 + frame).groupby(frame.index.year).prod() - 1


# ============================== 4. EVERYTHING IN ONE CALL ==============================

def run_strategy(prices, rf_annual, weights, bench_weights, market=None,
                 freq="Q", cost_bps=5.0, periods=12, start=None, end=None):
    """Returns -> risk-free -> backtest of strategy and benchmark -> statistics."""
    px = prices.loc[start:end]
    rets = px.pct_change().dropna()
    rf = periodic_rf(rf_annual, rets.index, periods)
    mkt = None
    if market is not None:
        mkt = market.reindex(px.index).pct_change().reindex(rets.index).rename("market")
    port = backtest(rets, weights, freq, cost_bps)
    bench = backtest(rets, bench_weights, freq, cost_bps)
    stats = pd.DataFrame({
        "Strategy": performance_stats(port["returns"], rf, bench["returns"], mkt, periods),
        "Benchmark": performance_stats(bench["returns"], rf, bench["returns"], mkt, periods)})
    return {"asset_returns": rets, "rf": rf, "market": mkt, "port": port, "bench": bench, "stats": stats}
