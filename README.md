# Core Balanced + Gold Portfolio (60/30/10) — interactive backtest

Streamlit app accompanying the **2270 Financial Modeling group assignment** (Nova SBE) of Moodle group **CK**:
Lorenzo Mattia Carbognin (81501), Vittoria Cristani (78701), Alessandro Galli (80842),
Isabella Paltrinieri (77753), Anna Rossi (79271).

**Live app:** https://fm-60-30-10.streamlit.app/

The app backtests a portfolio of US equities (SPY), US investment-grade bonds (AGG) and gold (GLD) against a
benchmark and lets the user change the **weights, benchmark, rebalancing frequency, trading costs and sample
period**. It reports cumulative performance (all series start at 1), annualised average return, volatility,
Sharpe ratio, CAPM alpha and beta (beta not annualised), information ratio, maximum drawdown, calendar-year
returns and the drift of the weights.

## Consistency with the notebook
`strategy_core.py` implements the same calculations as the course notebook; with default settings
(60/30/10, 60/40 benchmark, quarterly rebalancing, 5 bps, 2005–2025) the app reproduces Table 1 of the notebook.
Small differences can appear only if Yahoo Finance revises its adjusted prices between runs.

## Repository contents
| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface |
| `strategy_core.py` | Data download, backtest, performance measures |
| `requirements.txt` | Python dependencies (yfinance version fixed, because its interface changes often) |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
```
If the online app has gone to sleep, click "Yes, get this app back up!" and wait about a minute.

## Data and method (as in the course notebooks)
* Monthly adjusted close prices (`interval='1mo'`, `auto_adjust=True`, i.e. total returns) from Yahoo Finance via
  `yfinance`; market = S&P 500 total-return index `^SP500TR`; risk-free rate = 3-month T-bill (FRED `TB3MS`,
  read from FRED's CSV link; Yahoo `^IRX` only if FRED is unreachable), divided by 12 and lagged one month.
* Simple returns; portfolio return = sum of weight × return; weights drift between rebalancing dates and are reset to
  target at the close of the last month of each month/quarter/year (no look-ahead: weights are fixed at the previous close).
* Trading cost = cost (bps) × |change in weights| on each rebalancing date.
* Annualisation ×12 / √12; CAPM beta = Cov/Var on excess returns vs the market (not annualised), alpha ×12;
  information ratio vs the selected benchmark = 12 × mean(Rp − Rb) / (√12 × std(Rp − Rb)); drawdown = V / high-water mark − 1.

## Disclaimer and AI use
Academic project; not investment advice. Backtested results are hypothetical. The code was written with the help of
generative AI (Claude, Anthropic) and checked by the group by comparing the app's default output with Table 1 of the notebook.
