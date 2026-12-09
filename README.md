# INDODAX Quant Trading System

Status: **Milestone 1 verified live (2026-11-19). Phase 2: private read-only client.** No orders, `trading_enabled: false`.

## Quick start (Linux, macOS or native Windows; needs Python >= 3.12)
```bash
bash scripts/env_check.sh                 # environment assessment (changes nothing)
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                   # runtime pins for reproducible installs: requirements.lock
ruff check quant scripts tests && mypy    # lint + types (also run in CI)
python -m pytest -q                       # expect: 191 passed (all offline)
python -m scripts.check_markets           # live public data, BTCIDR + ETHIDR
```
Exit codes: `0` all markets valid · `1` a market is DISABLED (see `!` lines) · `2` exchange unreachable.
Each run writes `reports/market_check_<UTC>.json` with the raw exchange payloads and every validation result.

## Revision log (branch `claude/revision-phase0-1`)
Phase 0 (package + CI) and Phase 1 (core fixes). Details and rationale:
- **Backtest/runner divergence found and made testable.** The paper runner rotates BTC->ETH on the same day (`decide`
  returns the new target immediately). The original engine exited at the next open and only re-entered one bar later.
  `BTConfig.same_bar_rotation=True` matches the runner; `tests/unit/test_parity.py` replays history through `quant.signals.decision`
  and asserts identical trades (on the synthetic fixture the legacy engine disagreed on 5 of 11 entry times).
  **The D2 numbers quoted below were produced with the legacy default (`False`) and must be re-run with `True` (Phase 2).**
- **Runner order changed:** books -> stop -> halt -> candles -> daily decision. A candle-data problem can no longer disable the stop.
  Candles are validated with `validate_for_decision` (stale/malformed/duplicate or a gap in the last 14 days => no decision), and the
  decision day must be exactly the latest complete UTC day (`is_fresh`), otherwise the run fails closed.
- **Fees come from `/api/pairs`** (`quant/costs.py`), raised to a measured effective rate if `config/exchange.yaml: fees.measured_*`
  is set (measure it with `scripts.check_account`). Missing metadata => refuse, never guess. `scripts/backtest.py` still carries its
  hardcoded research costs as documented fallbacks until Phase 2 rewires the research scripts.
- **Sizing is one shared function** (`quant/portfolio/sizing.py`): `fixed_fractional` (original, default) or `vol_target`.
  With a 3xATR daily stop, 0.25% risk means a position of only a few percent of equity; that is why the headline return is ~1.3%/yr.
  Choose the mode from the Phase 2 return/drawdown table, not by feel.
- **New safety behaviour:** `cooldown_days_after_stop` (engine: `cooldown_bars`), halt now flattens (`flatten_on_halt`), private client
  bisects full pages instead of truncating and throttles requests. (An early draft of this revision lowercased every symbol;
  the official docs use UPPERCASE for openOrders/order and lowercase only for the history endpoints, so casing stays per endpoint, now test-locked.)
- Defaults keep the original numbers reproducible: `same_bar_rotation=False`, `cooldown=0`, `sizing=fixed_fractional`.

## Strategy research status (2026-11-19)

> **Status of the numbers below:** they predate the parity fix, the experiment ledger and the block bootstrap (see the revision log).
> Re-run `python -m scripts.research_d2` on your own data before relying on them. The p-value quoted below used an i.i.d. bootstrap
> and was not adjusted for the 17 variants tried; the new report adds a stationary-bootstrap p and a Sidak adjustment over every
> variant in the ledger (the adjustment is deliberately conservative: sizing variants share the same trades but each counts as a trial).
17 pre-declared variants were tested on INDODAX data with conservative fills and full costs.
- Rejected: Donchian breakout (15m/1H/4H), daily SMA200 trend, 4H mean reversion, and three Fear & Greed sentiment rules.
- **PROMISING: D2 weekly momentum rotation on BTC/ETH** (`quant/signals/daily_models.py`, params lookback 28 / SMA100 / 3×ATR stop):
  - 2018-11 → 2026-11: 75 trades, PF 2.87, expR +0.57, bootstrap P(mean ≤ 0) = 0.002, positive without the top-3 trades, 6/8 years positive.
  - True out-of-sample (2018–2023, never seen when the rule was declared): expR +0.82.
  - All 30 neighbouring parameter sets are positive.
  - Weak years: 2022 and 2026.
  - Not CANDIDATE under spec 12.4, because 75 trades is fewer than 200 (low turnover by design).
  - At 0.25% risk it makes about 1.3%/yr with max DD about 3%. Sharpe is about 1.1 at any risk level.

## Real-data results so far (run on 2026-12-09, INDODAX BTC/ETH, 2023-12 to 2026-12)
- **D2 weekly rotation:** all 10 variants REJECT. 18-22 trades, trial-adjusted p ~0.999, best CAGR 2.9% at maxDD 8%.
  The earlier "PROMISING / Sharpe 1.1" claim does NOT reproduce on this data; treat it as withdrawn.
- **Daily lane (3 hypotheses):** all REJECT with ~200 trades each, expR -0.08 to -0.18, PF 0.37-0.80, worse with fees x2.
  Costs of ~0.5-0.7% per round trip exceed what daily moves pay. No daily-trading edge exists in this data.
- **Benchmarks (same window):** buy-and-hold BTC+ETH CAGR -0.22%, maxDD -64%; naive SMA100 filter CAGR 11%, maxDD -31%,
  Sharpe 0.51 (t-stat ~0.9: not statistically distinguishable from luck over 3 years).
- **Trend-hold lane (`scripts.research_trend_lane`):** declared after seeing the benchmark, so it is judged with the
  trial-adjusted bar; run it before building any paper lane for it.
- **Wide combination search (`scripts.research_search`):** 1,392 indicator combinations (16 conditions, up to 3 at once,
  equal-weight or single-coin) searched on the first 70% of days only; the top-1 by train Sharpe is tested ONCE on the
  locked last 30%. The holdout is single-use (the ledger refuses a second look for the same data window). A null run on
  block-shuffled returns shows how good the best train Sharpe looks by luck alone. Expect REJECT unless a combination
  clearly beats that luck level AND survives the holdout.

## Phase 2: honest research tooling
```bash
python -m scripts.research_d2 [--db data/historical/candles.db] [--ledger data/research_ledger.db]
```
Runs D2 under the legacy and the runner-equivalent execution, a cooldown grid, a risk/vol-target sizing table, buy-and-hold and
SMA100-filter benchmarks over the same window, and a fee/slippage x2 stress. Output: `reports/research_d2_<UTC>.{md,json}`.
- `quant/research/ledger.py`: every variant is **declared before it runs**; re-running the same (name, params) is not a new trial,
  changing a param is. The 17 pre-ledger variants are carried as `LEGACY_VARIANTS`.
- `quant/research/stats.py`: stationary bootstrap with block lengths 1/4/8 (b=1 is the old i.i.d. result); the verdict uses the worst block
  and the trial-adjusted p. PROMISING needs n>=40, PF>1.3, both halves positive, adjusted p<0.05, positive without top-3 trades, >=60% positive years.
- Compare the strategy to the benchmarks at **equal volatility**, not equal capital: with the draft sizing the strategy is mostly in cash.
- Running it needs the candle DB (`scripts.backfill`), which requires network access to INDODAX. The numbers it printed during development came from
  synthetic data and prove the mechanics only.

## Paper trading (D2, UNVALIDATED LIVE)
```bash
python -m scripts.paper_trade        # run hourly via cron; idempotent, single-instance lock
crontab -e   # add:  5 * * * * cd $HOME/quant-trading-system && .venv/bin/python -m scripts.paper_trade >> logs/paper_cron.log 2>&1
```
State lives in `data/paper.db`, and one line per run goes to `reports/paper_daily.csv`. The stop is synthetic, checked against the live bid on every run.
Live trading stays OFF until at least 4–8 weeks of paper trading match the backtest (spec 12.5).

## Phase 2: private read-only
```bash
cp .env.example .env && chmod 600 .env   # fill INDODAX_API_KEY / INDODAX_API_SECRET (TAPIv2 key, Reading only)
python -m scripts.check_account --days 30
```
Exit codes: `0` OK · `2` auth/exchange error · `3` **UNSAFE: withdrawal permission enabled → revoke key**.
It checks `canTrade/canWithdraw/canWithdrawFiat`, lists non-zero balances and open orders, and computes the
**effective fee incl. tax** from real fills (`myTrades.commission`). Output goes to `reports/private/` (git-ignored).
The client only allows 5 GET paths. Withdraw, order and cancel are impossible by construction.

## What it checks (spec 3.5 / 4.3)
| Check | Source |
|---|---|
| Clock skew vs exchange | `GET /api/server_time` |
| Min order (IDR & coin), precision, maker/taker fee, maintenance/suspended | `GET /api/pairs` |
| Tick size | `GET /api/price_increments` |
| Best bid/ask, spread, crossed book | `GET /api/v2/ticker/bookTicker` |
| Order-book depth (IDR value), sort order | `GET /api/v2/depth` |
| 15m/1h/4h OHLCV: gaps, duplicates, impossible OHLC, stale, open candle | `GET /tradingview/history_v2` |

Fees and minimum order sizes come from the API on every run and are never hardcoded.

## Findings from the official docs (read 2026-11-19)
- **No native stop orders in Trade API V2.** `POST /api/v2/order` accepts only `LIMIT`/`MARKET`; `STOP_LIMIT` returns `stop_limit_not_available`. The stop-loss must therefore be a **locally monitored synthetic stop** (spec 5.5). It must never be described as exchange-held.
- Trade API V2 public has no candles or pair metadata, so this milestone uses the legacy public endpoints for those (both documented).
- Rate limits: legacy public 180/min, V2 public 300/min. The client throttles itself to about 120/min.
- `/api/pairs` returns `trade_fee_percent_maker/taker` per pair, which can feed the fee model. Taxes are not in that field; check the `commission` in `GET /api/v2/myTrades` once private read-only access is in place (Phase 2).

## Layout
```
config/                 exchange.yaml risk.yaml strategy.yaml settings.yaml
quant/core/             logging_setup.py    (JSON logs + secret redaction)
quant/data/collectors/  indodax_public.py (GET-only), indodax_private.py (read-only), historical.py, sentiment.py
quant/data/validators/  market.py           (pure validation functions)
quant/database/         candle_store.py     (raw OHLCV, SQLite)
quant/indicators/       core.py             (EMA, ATR, ADX, Donchian, SMA)
quant/signals/          trend_breakout.py (v1/v2 baseline), daily_models.py (D1-D3 incl. D2 rotation), fear_greed.py (S1-S3)
quant/backtest/         engine.py           (bar-by-bar, conservative fills)
quant/execution/        paper_broker.py     (SQLite-persistent paper broker)
scripts/                research + runner entry points, run as `python -m scripts.<name>` from the repo root
tests/unit/             77 tests, no network
.github/workflows/      ci.yml              (ruff, mypy, pytest on 3.12 + 3.13; numpy 2.5 needs >=3.12, the earlier 3.11 leg could never install)
```
Module renames from the first draft: `strategies/v3.py` -> `quant/signals/daily_models.py`, `strategies/v4.py` -> `quant/signals/fear_greed.py`, `backtesting/` -> `quant/backtest/`.

## Phase 4: live execution layer (built, NOT armed)
Nothing here has touched the real exchange: it was built from the official Trade API V2 docs and tested against an
in-memory fake exchange. Network to INDODAX is blocked in the build sandbox, so **the first real order is a smoke test
only you can run**, at the minimum notional (Rp10k), after the promotion gate in Phase 3.

| Piece | File | What it guarantees |
|---|---|---|
| Write client | `quant/data/collectors/indodax_trade.py` | only POST/DELETE `/api/v2/order`; symbol allowlist; hard per-order cap; a POST is **never retried blindly** (timeout/5xx raise `AmbiguousOrderError`, you reconcile by `clientOrderId`) |
| Live broker | `quant/execution/live_broker.py` | order journal written **before** sending; fills (real avg price, fee+tax) from `myTrades`; exits never blocked by limits; unresolved order => halt + alert, never a guess |
| Gates + limits | `quant/execution/guards.py` | all three: `TRADING_MODE=live`, `IS_PRODUCTION_INSTANCE=true`, `config/LIVE_CONFIRMED` containing `I-ACCEPT-REAL-MONEY-RISK`; kill switch `touch config/KILL`; per-day entry/order/loss counters persisted in sqlite |
| Watchdog | `scripts/watchdog.py`, `quant/runners/watchdog.py`, `deploy/quant-watchdog.service` | bid every 15 s, MARKET sell on stop/kill, heartbeat file, loud alert if blind with a position open |
| Daily job | `scripts/daily_job.py` | the D2 decision once per UTC day (idempotent); stops are the watchdog's job, not the cron's |
| Alerts | `quant/notify.py` | Telegram via `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`; silent no-op if unset |

Live lane caps (`config/risk.yaml: live`): Rp50k marked capital, max 1 entry/day, daily loss cap Rp5k, cumulative loss
>= 30% => live disabled and back to paper. Because risk-based sizing at Rp50k gives orders below the exchange minimum,
live uses `fixed_notional`; the loss per stop is then ~9% of the order (3xATR), which is why the daily cap exists.

Known limits: INDODAX has no native stop, so a stop is only as good as the watchdog's uptime and the market's
liquidity (a gap fills at the market, worse than the stop). No deadman switch yet (the cancel-all endpoint only cancels
open orders, not positions, and this lane uses market orders). Drills covered by tests: timeout after accept,
timeout and order lost, duplicate clientOrderId, restart with an open position, balance mismatch, partial sell, kill
switch, blind watchdog.

## Phase 3: the daily-trading lane (declared, NOT proven)
`quant/research/daily_lane.py` declares three daily hypotheses in the ledger before any result is seen: trend pullback,
RSI(2) reversion, volatility breakout (all flat within 24h, live taker costs, fees x2 stress, >= 40 trades).
`python -m scripts.research_daily_lane` runs them on real 4H candles. **No real-data result exists yet** (sandbox has no
INDODAX access); tests only prove the mechanics (declared-before-run, no look-ahead, 24h cap, noise gets REJECT).
The repo's earlier research rejected every high-frequency variant after costs, so REJECT is the expected outcome.

Promotion path: `scripts.promotion_check` -> `config/PROMOTION.json` (>= 30 paper days, expR > 0, realized slippage
<= 1.5x model from your own minimum-size smoke test, zero CRITICAL incidents). `approved_by_owner` is only ever set by
you, by hand; the file expires after 14 days and live start-up refuses without it.

## Safety
- `.env` is git-ignored; `.env.example` has empty placeholders. No key is needed yet.
- The public client has no order, cancel or withdraw methods, and a unit test enforces this.
