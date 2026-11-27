# Core Balanced + Gold Portfolio (60/30/10) — interactive backtest

Streamlit app accompanying the **2270 Financial Modeling group assignment** of group `[MOODLE GROUP NAME]`
(`[Member 1]`, `[Member 2]`, `[Member 3]`, `[Member 4]`, `[Member 5]`, `[Member 6]`).

**Live app:** `[STREAMLIT APP URL]`

The app backtests a portfolio of US equities (SPY), US investment-grade bonds (AGG) and gold (GLD) against a
benchmark and lets the user change the **weights, benchmark, rebalancing frequency, trading costs and sample
period**. It reports cumulative performance (both series start at 1), annualised average return, volatility,
Sharpe ratio, alpha, beta (not annualised), information ratio, tracking error, maximum drawdown and
calendar-year returns.

## Consistency with the notebook
All calculations live in `strategy_core.py`. The course notebook embeds **the same file verbatim**, so the app's
default settings (60/30/10, 60/40 benchmark, quarterly rebalancing, 5 bps, 2005–2025) reproduce the notebook and
the prospectus. Small differences can appear only if Yahoo Finance revises its adjusted prices between runs.

## Repository contents
| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface |
| `strategy_core.py` | Data download, backtest, performance measures (shared with the notebook) |
| `tests/test_core.py` | Validation tests (synthetic data; no internet needed) |
| `notebook/` | The course notebook (same engine, generates the prospectus) |
| `requirements.txt` | Python dependencies |
| `.streamlit/config.toml` | Theme |

## Run locally
```bash
git clone [GITHUB REPOSITORY URL]
cd <repository-folder>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                     # opens http://localhost:8501
```
Run the tests with `pip install pytest && pytest -q`.

## Data and method (aligned with the course notebooks)
* Monthly adjusted close prices (`interval='1mo'`, `auto_adjust=True`, i.e. total returns) from Yahoo Finance via
  `yfinance`; market = S&P 500 total-return index `^SP500TR`; risk-free rate = 3-month T-bill (FRED `TB3MS`,
  read from FRED's CSV link; Yahoo `^IRX` as fallback), divided by 12 and lagged one month.
* Simple returns; portfolio return = sum of weight × return; weights drift between rebalancing dates and are reset to
  target at the close of the last month of each month/quarter/year (no look-ahead: weights are fixed at the previous close).
* Trading cost = cost (bps) × |change in weights| on each rebalancing date.
* Annualisation ×12 / √12; CAPM beta = Cov/Var on excess returns vs the market (not annualised), alpha ×12;
  information ratio vs the selected benchmark = √12 × mean(Rp − Rb) / std(Rp − Rb); drawdown = V / high-water mark − 1.

## Deploying on Streamlit Community Cloud
1. Push this folder to a **public** GitHub repository (see below).
2. Go to <https://share.streamlit.io>, sign in with GitHub and click **Create app → Deploy a public app from GitHub**.
3. Select the repository, branch `main`, main file `app.py`; under *Advanced settings* choose Python 3.11 or 3.12.
4. Click **Deploy**. Copy the resulting `https://<name>.streamlit.app` URL into this README, the notebook and the prospectus.
5. Open the URL in a private browser window to confirm graders can access it without logging in.

If the app shows a data-download error, Yahoo Finance is rate-limiting the shared server; reloading after a minute usually solves it (data are cached for 24 h once downloaded).

## Creating the GitHub repository
```bash
cd <this-folder>
git init && git add . && git commit -m "Streamlit app for 60/30/10 portfolio backtest"
git branch -M main
git remote add origin https://github.com/<user>/<repository>.git   # create the empty repo on github.com first
git push -u origin main
```

## Disclaimer and AI use
Academic project; not investment advice. Backtested results are hypothetical. The code was written with the
help of generative AI (Claude, Anthropic) and checked by the group with the tests in `tests/` and by comparison with
the notebook output.
