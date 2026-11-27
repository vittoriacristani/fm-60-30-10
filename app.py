"""
Streamlit app - Core Balanced + Gold Portfolio (60/30/10).

Lets the user change the allocation, benchmark, rebalancing rule, trading costs and
sample period, and recomputes performance with strategy_core.py - the same engine
that is embedded in the course notebook, so default settings reproduce the notebook.

Run locally:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import streamlit as st

import strategy_core as sc

# ---- Fixed settings (identical to the notebook defaults) ----------------------------------
DOWNLOAD_START, DOWNLOAD_END = "2004-11-01", "2026-01-01"   # yfinance end is exclusive
INTERVAL, PERIODS, ROLL = "1mo", 12, 60                      # monthly data, as in the notebook
FIRST_YEAR, LAST_YEAR = 2005, 2025
TICKERS = ["SPY", "AGG", "GLD"]
NAMES = {"SPY": "US equities (SPY)", "AGG": "US inv.-grade bonds (AGG)", "GLD": "Gold (GLD)"}
COL = {"Strategy": "#257de0", "Benchmark": "#f47230", "Market": "#00b894"}
BENCHMARKS = {"60/40 (60% SPY / 40% AGG)": {"SPY": 0.6, "AGG": 0.4, "GLD": 0.0},
              "100% US equities (SPY)": {"SPY": 1.0, "AGG": 0.0, "GLD": 0.0}}
PCT_ROWS = {"Annualised average return", "CAGR (geometric)", "Annualised volatility", "Cumulative return",
            "Maximum drawdown", "Average risk-free rate (ann.)", "Alpha vs market (ann.)",
            "Alpha vs benchmark (ann.)", "Tracking-error risk (ann.)"}

st.set_page_config(page_title="60/30/10 Portfolio Backtest", layout="wide")


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_data():
    prices = sc.download_prices(TICKERS, DOWNLOAD_START, DOWNLOAD_END, INTERVAL)
    market = sc.download_prices([sc.MARKET_TICKER], DOWNLOAD_START, DOWNLOAD_END, INTERVAL)[sc.MARKET_TICKER]
    rf = sc.download_risk_free(DOWNLOAD_START, DOWNLOAD_END, INTERVAL)
    return prices, market, rf, rf.attrs.get("source", "")


def fmt(k, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v * 100:.2f}%" if k in PCT_ROWS else f"{v:.2f}"


# ---- Sidebar: assumptions ------------------------------------------------------------------
st.sidebar.header("Assumptions")
eq = st.sidebar.slider("Equities – SPY (%)", 0, 100, 60, 5)
bd = st.sidebar.slider("Bonds – AGG (%)", 0, 100, 30, 5)
gd = 100 - eq - bd
st.sidebar.markdown(f"**Gold – GLD: {gd}%** (remainder, so weights sum to 100%)")
bench_label = st.sidebar.selectbox("Benchmark", list(BENCHMARKS))
freq_label = st.sidebar.selectbox("Rebalancing", list(sc.REBALANCE_FREQS.values()), index=2)
freq = {v: k for k, v in sc.REBALANCE_FREQS.items()}[freq_label]
cost = st.sidebar.slider("Trading cost (bps per unit of turnover)", 0, 50, 5, 1)
y0, y1 = st.sidebar.slider("Sample period (calendar years)", FIRST_YEAR, LAST_YEAR, (FIRST_YEAR, LAST_YEAR))

st.title("Core Balanced + Gold Portfolio — interactive backtest")
st.caption("Monthly total-return backtest of SPY / AGG / GLD (Yahoo Finance via yfinance; risk-free rate from FRED). "
           "Defaults (60/30/10, 60/40 benchmark, quarterly, 5 bps, 2005–2025) reproduce the course notebook. "
           "Hypothetical results; past performance is not a reliable indicator of future results.")

if gd < 0:
    st.error(f"Equity + bond weights add up to {eq + bd}%. Reduce them so that the total does not exceed 100%.")
    st.stop()
if y1 - y0 < 2:
    st.warning("Very short samples give unreliable statistics; at least 3 years are recommended.")

weights = {"SPY": eq / 100, "AGG": bd / 100, "GLD": gd / 100}
bench_w = BENCHMARKS[bench_label]

try:
    with st.spinner("Downloading price data from Yahoo Finance…"):
        prices, market, rf_annual, rf_source = load_data()
except Exception as e:  # network or Yahoo rate-limit problems
    st.error(f"Could not download market data ({e}). Yahoo Finance may be rate-limiting requests; "
             "please reload the page in a minute.")
    st.stop()

prices = prices.dropna(how="all").loc[DOWNLOAD_START:]
before = prices.index[prices.index < f"{y0}-01-01"]
if len(before) == 0:
    st.error("No price available before the chosen start year.")
    st.stop()
inception = before[-1]                     # buy at the close of December of the previous year
end = f"{y1}-12-31"
window = prices.loc[inception:end]
if window.isna().any().any():
    st.error("Missing prices in the selected period; choose a later start year.")
    st.stop()

res = sc.run_strategy(prices, rf_annual, weights, bench_w, market, freq, cost, PERIODS, start=inception, end=end)
pr, br, rf, mr = res["port"]["returns"], res["bench"]["returns"], res["rf"], res["market"]
same = weights == bench_w
s_p = sc.performance_stats(pr, rf, br, mr, PERIODS)
s_b = sc.performance_stats(br, rf, br, mr, PERIODS)

# ---- Headline metrics ----------------------------------------------------------------------
st.subheader(f"Strategy {eq}/{bd}/{gd} vs benchmark {bench_label}")
c = st.columns(6)
c[0].metric("Avg return (ann.)", fmt("Annualised average return", s_p["Annualised average return"]),
            f"{(s_p['Annualised average return'] - s_b['Annualised average return']) * 100:+.2f} pp vs bench.")
c[1].metric("Volatility (ann.)", fmt("Annualised volatility", s_p["Annualised volatility"]),
            f"{(s_p['Annualised volatility'] - s_b['Annualised volatility']) * 100:+.2f} pp", delta_color="inverse")
c[2].metric("Sharpe ratio", f"{s_p['Sharpe ratio']:.2f}", f"{s_p['Sharpe ratio'] - s_b['Sharpe ratio']:+.2f}")
c[3].metric("Beta vs market", f"{s_p['Beta vs market']:.2f}", f"{s_p['Beta vs market'] - s_b['Beta vs market']:+.2f}",
            delta_color="off")
c[4].metric("Alpha vs market (ann.)", fmt("Alpha vs market (ann.)", s_p["Alpha vs market (ann.)"]), f"t = {s_p['Alpha t-stat']:.2f}",
            delta_color="off")
c[5].metric("Information ratio vs benchmark", fmt("Information ratio", s_p["Information ratio"]))
st.caption("Beta and alpha: CAPM against the S&P 500 total-return index (excess returns over the T-bill). "
           "Information ratio: against the selected benchmark. Beta is not annualised.")
if same:
    st.info("Strategy and benchmark weights are identical, so the information ratio is undefined.")

# ---- Charts ---------------------------------------------------------------------------------
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "legend.frameon": False, "font.size": 9})
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Cumulative performance", "Drawdowns", "Calendar years",
                                        "Rolling alpha & beta", "Weights over time"])
wp, wb, wm_ = sc.wealth_index(pr, inception), sc.wealth_index(br, inception), sc.wealth_index(mr, inception)
with tab1:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(wm_.index, wm_, color=COL["Market"], lw=1.1, ls="--", label="S&P 500 TR (market)")
    ax.plot(wb.index, wb, color=COL["Benchmark"], lw=1.6, label=f"Benchmark: {bench_label}")
    ax.plot(wp.index, wp, color=COL["Strategy"], lw=1.9, label=f"Strategy {eq}/{bd}/{gd}")
    ax.axhline(1, color="#999999", lw=0.8)
    ax.set_ylabel("Value of 1 USD invested (start = 1)"); ax.set_xlabel("Date")
    ax.set_title(f"Growth of 1 USD invested at the end of {inception:%b %Y} (net of {cost} bps trading costs)")
    ax.legend(loc="upper left")
    st.pyplot(fig)
with tab2:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for name, r in [("Benchmark", br), ("Strategy", pr)]:
        dd = sc.drawdown(r)
        ax.plot(dd.index, dd, color=COL[name], lw=1.3, label=f"{name} (max {dd.min():.1%})")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Decline from previous peak"); ax.legend(loc="lower left")
    st.pyplot(fig)
with tab3:
    cal = sc.calendar_year_returns(pd.concat({"Strategy": pr, "Benchmark": br}, axis=1))
    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = np.arange(len(cal)); w = 0.38
    ax.bar(x - w / 2, cal["Strategy"], w, color=COL["Strategy"], label="Strategy")
    ax.bar(x + w / 2, cal["Benchmark"], w, color=COL["Benchmark"], label="Benchmark")
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks(x, cal.index.astype(str), rotation=90)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0)); ax.legend()
    st.pyplot(fig)
    st.dataframe((cal * 100).round(2).rename(columns=lambda c: f"{c} (%)"))
with tab4:
    if len(pr) < ROLL + 1:
        st.info(f"Rolling estimates need more than {ROLL} months of data; choose a longer sample.")
    else:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.2))
        for name, r in [("Benchmark", br), ("Strategy", pr)]:
            ra, rb = sc.rolling_alpha_beta(r, mr, rf, ROLL)
            a1.plot(rb.index, rb, color=COL[name], label=name)
            a2.plot(ra.index, 1200 * ra, color=COL[name])          # monthly decimal -> % p.a.
        a1.set_title(f"Rolling {ROLL}-month beta vs market"); a2.set_title(f"Rolling {ROLL}-month alpha (% p.a.)")
        a2.axhline(0, color="#999999", lw=0.8); a1.legend()
        st.pyplot(fig)
with tab5:
    wm = res["port"]["weights"]
    st.area_chart(wm.rename(columns=NAMES))
    st.caption("Start-of-month weights. Between rebalancing dates the weights drift with relative prices.")

# ---- Full statistics -----------------------------------------------------------------------
st.subheader("Performance statistics")
rows = ["Annualised average return", "CAGR (geometric)", "Annualised volatility", "Sharpe ratio",
        "Alpha vs market (ann.)", "Alpha t-stat", "Beta vs market", "R-squared vs market", "Information ratio",
        "Tracking-error risk (ann.)", "Alpha vs benchmark (ann.)", "Beta vs benchmark", "Maximum drawdown",
        "Cumulative return", "Average risk-free rate (ann.)"]
table = pd.DataFrame({"Strategy": [fmt(k, s_p.get(k)) for k in rows],
                      "Benchmark": [fmt(k, s_b.get(k)) if k != "Information ratio" else "–" for k in rows]},
                     index=rows)
st.table(table)
turn = res["port"]["turnover"]
yrs = len(pr) / PERIODS
st.caption(f"Sample {pr.index[0]:%b %Y} – {pr.index[-1]:%b %Y} ({len(pr)} monthly returns). "
           f"Risk-free: {rf_source}. Annual turnover {turn.sum() / yrs:.1%}.")

with st.expander("How to read these measures"):
    st.markdown("""
* **Annualised average return** – mean monthly return × 12 (arithmetic). CAGR is the compound growth rate actually experienced.
* **Volatility** – standard deviation of monthly returns × √12: the typical size of yearly fluctuations.
* **Sharpe ratio** – average excess return over the 3-month T-bill divided by its volatility, × √12.
* **Beta / alpha (CAPM)** – β = Cov(Rp − rf, Rm − rf) / Var(Rm − rf) against the S&P 500 total-return index; α = mean(Rp − rf) − β·mean(Rm − rf), × 12. **Beta is not annualised.** The rolling tab re-estimates both on the last 60 months.
* **Information ratio** – mean(Rp − Rb) / std(Rp − Rb) × √12 against the selected benchmark: reward per unit of tracking-error risk.
* **Maximum drawdown** – the worst fall below the high-water mark (month-end values).

*Method:* adjusted (total-return) monthly prices; weights fixed at the previous month-end (no look-ahead) and drifting
between rebalancing dates; rebalancing at the period-end close; cost = bps × |change in weights|. Same code as the course
notebook (`strategy_core.py`).
""")
