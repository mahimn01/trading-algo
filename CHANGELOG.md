# Changelog

Complete project history, regenerated from `git log` on 2026-04-14. Every
commit on `main` (and every commit pending merge) is listed with its author
date and short SHA.

## 2026-12

### Unreleased: order safety and backtest fixes

- Cancelling works during a halt: `cancel-order`, `ibkr_tool cancel` and
  `ibkr_tool cancel-all`. Placing and changing orders stay refused.
- With `TRADING_CONSTITUTION_REQUIRED=true`, every trading loop checks each
  order against the 16 written rules right before sending it. Before, the
  broker refused every order of a loop.
- `run.py` and `python -m trading_algo.run_momentum_live` read `.env` and
  need `TRADING_LIVE_ENABLED=true`. They also follow `TRADING_DRY_RUN`,
  `TRADING_CONSTITUTION_REQUIRED` and `TRADING_CONFIRM_TOKEN_REQUIRED`. New
  option `run.py --confirm-token`.
- `wheel-live` buys back as many contracts as it sold. It used to buy back
  the number of its next trade, or 1.
- `wheel-live` compares the account with what the strategy believes before
  every decision, and sends nothing while they differ. It used to count every
  order as filled. After a refused sale it bought back an option it never
  sold, and after a buy-back that didn't fill it sold the next one on top.
  While an option is open, only that option has to agree.
- `wheel-live` refuses `--dte` below 32. With less it could sell an option
  and buy it back a day later.
- `wheel-live` knows when its option really expires. It used to be up to 17
  days off. It also sells the next option a day after the last one is gone,
  and no longer counts Saturday and Sunday as trading days.
- `data/audit` and `data/idempotency.sqlite` are always in the project
  folder. They used to be in the folder a command was started from, and
  files left there are no longer read.
- The stock backtester decides only when every stock's bar of that time is
  in. With several stocks it used to see a little of the next day's prices.
- Slippage in the stock backtester always goes against the trade. Selling
  part of a position used to get a better price than the market's.
- Ran the ten-year backtest again. The return fell from 151.28% to 79.57%
  with the first of these two fixes and to 71.06% with both. The Sharpe
  ratio fell from 0.48 to 0.18 and 0.13.
- A target weight is the size a position should end up with. The controller
  and the stock backtester added it to what was already held, so a position
  near its limit couldn't shrink or turn round. The 71.06% above had this
  mistake and is far too high. Orders from `run.py` don't change, because it
  never tells the controller what it holds.
- The Orchestrator strategy keeps trading after its 500th bar. It counted the
  pause after a sale with a list that stops growing at 500 bars, so the pause
  never ended and it never traded that stock again. In the ten-year backtest
  it went silent on 15 January 2016. In `run.py` it could happen after about
  a week without a restart.
- The ten-year backtest charges commission on the shares that existed at the
  time. Its prices are adjusted for later splits, so it counted 40 times too
  many Nvidia shares in 2016. An order also costs at least 35 cents, as at
  Interactive Brokers. The runner has two new settings for this, `splits`
  and `min_commission`. The other backtest scripts don't use them yet.
- Ran the ten-year backtest again with these five mistakes fixed. The return
  fell to -10.78% and the Sharpe ratio to -0.66. A sixth mistake was still in
  it, because the test ran at the wrong pace. Pairs, momentum, cross-asset and
  flow pressure were written for one price a day and got one every five
  minutes. The Orchestrator sells everything at 15:55, but the test never
  asked it after 15:20.
- The stock backtester counts every sale of a part of a position as a closed
  trade, with the profit on those shares. It used to count only positions
  that were sold completely, and the profit factor matched the wrong buys and
  sales. The return of the last day is no longer left out.
- The ten-year report compares with SPY at the same moments of the day, shows
  how many bars are missing, and says that its windows are separate runs from
  a fresh start. For each window it also gives the Sharpe ratio of the
  ten-year run on the same dates. The deflated Sharpe ratio counts at least
  18 setups that were tried. It used to count 4.
- `download_10yr_data.py` gives Interactive Brokers the end time with its time
  zone. Without one it was read as UTC, so the saved prices miss the
  afternoon of 517 out of 522 Wednesdays. To get them, run it again with
  `--no-resume`.
- The ten-year script cuts every symbol to the same dates in its windows and
  its tables for single periods. TLT's prices start later, so TLT used to get
  other dates than the rest. The average Sharpe ratio of the 14 windows went
  from -0.63 to -0.73. The total return is the same.
- The deflated Sharpe ratio is worked out from the daily Sharpe ratio. The
  ten-year script, `run_validated_backtest.py`, `WalkForwardValidator` and
  `BacktestValidator` gave it the yearly one, which made almost every result
  look certain. For the ten-year test it was 0.184 at that point, and it has to
  be above 0.95. The reports in `validation_reports/` always had this right.
- The ten-year report says "NO EDGE" when the Sharpe ratio it compares with
  isn't above zero. It used to say "ACCEPTABLE" and "ROBUST".
- `run.py --multi-strategy` brings the account to what its strategies want.
  It used to send the full order again each time a strategy repeated a wish,
  and it never closed a position. Now it sends the difference, sells what no
  strategy asks for any more, and sends a closing order again if it was
  refused. It lists the shares it bought in
  `data/multi_strategy_<account>.json` and leaves all others alone. The
  strategies are asked when a 5-minute bar ends, as in the backtest, and
  those that count days get two years of daily prices at the start. After a
  restart it keeps a stock whose old prices are missing, or whose order is
  held back by the limit on the day's loss or on all positions together. A
  strategy's own limit on the number of stocks can still push one out. While
  a strategy fails, it keeps the stocks that no other strategy asks for.
- An order that only makes a position smaller passes the limits in `risk.py`
  and the 16 written rules. After a day with a big loss a trading loop
  couldn't sell what was losing. A missing price stopped a sale too. The
  controller also stayed silent for the rest of such a day. Now it still lets
  positions be closed.
- The limit against short positions in `risk.py` looks at the contract that is
  sold. It used to add up all options on the same stock, so a call you own made
  room for the sale of a put. A purchase no longer counts as a short sale.
- The 16 written rules and the stored check also compare the currency and an
  option's multiplier. Shares in Toronto used to cover the sale of shares with
  the same symbol in New York, and a check for one counted for the other. The
  price for a new order comes from its own listing, converted to US dollars.
- A change of an order has to name the same contract as the order. The checks
  looked at the stock that the change named, but it went out for the stock of
  the old order. In `llm-run`, a change also has to pass the limits in
  `risk.py`, which it used to skip.
- An order for an option on 10 shares can't go out as one on 100 shares any
  more. The list of contracts that the program had already looked up didn't
  tell the two apart if everything else was the same.
- In a combined order, a sold option only counts as part of a spread if the
  same order buys enough options to protect it. Any bought option of the same
  kind used to be enough, even one that expires earlier or only closes an old
  position. The same option can't be in two legs any more, and a ratio has to
  be 1 or more.
- The rule against more than half the account in one theme takes a closed
  position off the side it was on. Selling a put you own used to count as a
  new bet on rising prices.
- When a strategy stops naming a stock, the stock is sold. The controller took
  silence for "no change", and most strategies never say when they are done
  with a stock, so it stayed until something else sold it. The Orchestrator,
  the wheel and one crypto strategy say themselves when to sell
  (`names_all_holdings = False`).
- The controller adds up what several strategies want in one stock. Only the
  last wish used to count, and when the Orchestrator sold a stock, the other
  strategies' shares went with it. If one strategy wants a stock and another
  one wants to sell it short, the difference is held. Before, the less
  confident one was ignored. `conflict_resolution` sets this.
- The maximum number of positions per strategy works. It used to do nothing.
- The limit on all positions together only cuts what is being added, never
  what is held and still wanted. It comes after the scaling for volatility,
  which could go above it.
- The controller no longer takes for granted that an account once had
  $100,000. A smaller one looked as if it had lost the difference, and below
  $60,000 it couldn't buy anything.
- Pairs, momentum, cross-asset, flow pressure and reversal get one price a day
  and decide once a day. They used to count every 5-minute bar as a day.
- Momentum, cross-asset and flow pressure hand over the weights that their own
  strategy ends up with. Momentum sold stocks its strategy still wanted, and
  all three went past their strategy's own limits.
- Cross-asset and pairs only trade the stocks they are given. They used to
  trade the funds that are there for comparison as well.
- Pairs compares the distance between two stocks with its past, worked out
  with one ratio. It used to mix distances from different ratios. A pair that
  was just closed doesn't open again in the same decision.
- Strategies that only name their entries, such as the opening range, keep
  naming a trade until its stop, its target or its time.
- The overnight strategy pairs each close with the next day's open. It was off
  by a day once its lists were full.
- The Orchestrator's day starts with its first bar. It used to start with the
  second one. It buys nothing from 15:55 on, because it sells everything then.
  Its model of the market phase got no new prices after 468 bars, about six
  days. Now it gets them for as long as the program runs.
- In the stock backtester a decision happens when a bar ends
  (`bar_minutes`), a newer order replaces a waiting one, and closing orders
  are filled first. `start_date` works: earlier bars only warm the strategies
  up. `end_date` did nothing and is gone. The equity is worked out on every
  bar, also when nothing is held.
- A purchase that is cut because the cash runs out pays the commission of the
  shares it gets. It used to pay for the full order.
- A bar that is missing and gets filled in has no volume, and its only price
  is the last close. It used to be a copy of the bar before, so an order could
  fill at an open that was older than the close it was based on.
- In the ten-year report, SPY's total and its years cover the same time as
  the account's. They used to go from close to close.
- The ten-year report also shows what the result rests on. It has each
  strategy alone, SPY's Sharpe ratio and largest drop, and what the same
  share of the account would have made without any strategy, in equal parts
  of the seven stocks or in SPY. It also says on how many days the prices stop
  early, and that no part of it is a test on unseen data.
- The comparison with NautilusTrader was repeated after these changes. On
  Apple's daily prices from April 2016 to April 2026, without slippage, both
  engines make the same 1,585 trades with momentum and the same 1,158 with
  flow pressure. The two accounts never differ by more than 0.0001%.
- The Sharpe ratios of the stock backtests subtract no interest, because cash
  earns none there. They used to subtract 4.5% a year.
- Ran the ten-year backtest again after all of these changes. The five
  strategies gained 101.59%, with a Sharpe ratio of 0.98 and a largest drop of
  9.83%. SPY gained 235.09% between the same moments. With at least
  18 setups tried, the deflated Sharpe ratio is 0.816 at most, so the result
  doesn't pass the check. The files `backtest_results/10yr_*` are from this
  run. The settings were written down before it and not changed after it. Test
  runs the night before, with similar settings, had made about 75% to 90%.
- All of the profit comes from momentum, which gained 119.54% alone. Flow
  pressure alone gained 0.42%. Cross-asset lost 1.29%, pairs 3.89% and the
  Orchestrator 8.09%. On average 33.3% of the account was in stocks. Always
  keeping that share in equal parts of the seven stocks, without any
  strategy, would have gained 161.79%, and in SPY 54.60%.
- The tests run on GitHub on every push, with Python 3.11 and 3.13.

## 2026-10

### Unreleased — NautilusTrader backtest path

- Added `trading_algo/nautilus_backtest`, which runs the existing
  `TradingStrategy` adapters, unchanged, through NautilusTrader 2.0.0rc6.
  Decisions are made at each session's close and fill at the next session's
  open, priced by the repo's realistic cost model as NautilusTrader fee and
  fill models.
- A per-session ledger is reconciled against NautilusTrader's positions and
  account at every close. Exceptions in strategy callbacks, which
  NautilusTrader swallows, fail the run.
- Benchmark statistics against SPY come from NautilusTrader's analysis
  module, alongside an equal-weight buy-and-hold baseline.
- A parity check against `MultiStrategyBacktestRunner` agrees trade for trade
  on single-symbol runs (AAPL 2016-2026: 1,263 trades, max NAV difference
  4e-7). Multi-symbol runs are reported as not comparable, because the runner
  generates signals before every symbol's bar has arrived.
- New CLI `scripts/nautilus_backtest.py`, pinned dependencies in
  `requirements-nautilus.txt`, and 37 tests.

## 2026-07

### Unreleased — IBKR account CLI correctness and lifecycle hardening

- Replaced obsolete `reqAccountUpdates(subscribe, account)` calls with
  bounded, account-scoped `ib_async` 2.1 startup synchronization.
- Made `values` and `portfolio` return complete deterministic snapshots for
  every managed account, including multi-account logins.
- Corrected `positions.marketValue`, which was actually cost basis, to the
  accurately named `costBasis`; live mark-to-market remains in `portfolio`.
- Added read-only sessions, guaranteed disconnect/PnL cancellation cleanup,
  account validation, and normalization of IBKR unset numeric sentinels.
- PnL commands now require a real initial broker update and fail with a
  retryable timeout instead of emitting NaN/default-flat placeholder data.
- Bounded the supported dependency range to `ib_async>=2.1.0,<3.0.0`.

## 2026-05

### Unreleased — Wave T5: enterprise foundation (PIT data, cost realism, validation)

Branch: `enterprise-foundation-v1`. Foundation refactor that closes
five structural gaps identified in the deep audit of the trading-algo
codebase. ~3,000 LOC added (new modules + tests). 1054 → 1143 tests
(+89), zero regressions. PR-to-main acceptance gates per `PLAN.md`.

**The five gaps closed:**

1. **No point-in-time data correctness.** Every backtest above the
   legacy JSON cache used forward-adjusted prices and a hand-picked,
   currently-listed universe — silent forward bias + survivorship bias.
2. **Optimistic flat-bps fill model.** Same-bar close fills with a 5
   bps fixed slippage and no impact, no borrow cost, no real spread.
   Inflated returns by ~50–150 bps/year on liquid equity strategies and
   200–500 bps/year on shorts.
3. **Look-ahead in the bar loop.** Signals generated on bar T's close
   filled at bar T's close — strictly impossible in live trading.
4. **Optional idempotency, ephemeral risk state.** orderRef wasn't
   guaranteed at the broker layer; daily-loss + orders/day counters
   reset on every process restart.
5. **CSCV PBO formula bug + framework never used.** Validator code was
   correct in skeleton but reported the *complement* of PBO; `n_trials`
   was hardcoded to 1; no strategy had ever been run through the full
   suite.

**New modules** (all under `trading_algo/` unless noted):

- `data/schema.sql`: SQLite DDL for the bitemporal metadata layer:
  securities, ticker_history, splits, dividends, mergers, spinoffs,
  index_membership, risk_state, spread_cache, borrow_rates,
  migration_log. Bitemporal `known_from`/`known_to` columns; restatements
  append rows, never overwrite.
- `data/pit_store.py`: `PITStore` — SQLite metadata + pyarrow
  parquet bars partitioned by symbol/year. `upsert_security`,
  `record_ticker_change` (FB→META 2022-06-09 semantics),
  `add_split`/`add_dividend`/`add_index_membership`, `write_bars`,
  `read_bars(as_of=...)`, `restate_bar`. Atomic parquet writes via
  rename. 13 tests.
- `data/universe.py`: `UniverseResolver` — point-in-time index
  membership lookup. `get_universe('SP500', date(2008, 9, 15))` returns
  LEH-pre-bankruptcy. Hardcoded dev universes gated behind
  `allow_dev=True` so production strategies can't accidentally use
  survivorship-biased lists. 8 tests.
- `data/corporate_actions.py`: `AdjustmentEngine` — cumulative split
  factor at *query time* (storage stays unadjusted). AAPL pre-2014 bar
  viewed as of 2024 → factor 1/28 (7:1 then 4:1). Reload-after-future-
  split doesn't silently rewrite history. 5 tests.
- `data/migration.py` + `scripts/migrate_to_pit.py`: walks legacy
  `ibkr_data_cache` JSON files, parses two filename formats, writes
  Bars to PITStore, logs to `migration_log`. `reconcile()` spot-checks
  close-price equality post-import. CLI: `python
  scripts/migrate_to_pit.py --cache-dir <legacy> --pit-root <new>
  [--reconcile]`. 11 tests.
- `backtest_v2/cost_model.py`: layered estimators for institutional-
  grade fill realism (PLAN.md §2.3, full bibliography in module docstring):
    - `corwin_schultz_spread` — Corwin-Schultz 2012 (J. Finance 67:719)
      effective-spread estimator from two consecutive H/L pairs.
    - `abdi_ranaldo_spread` — Abdi-Ranaldo 2017 (RFS 30:4437) CHL
      triplet fallback for low-volume days.
    - `daily_effective_spread` — convenience: CS first, AR fallback.
    - `sqrt_impact_bps` — Toth-Bouchaud-CFM 2011 (PRX 1:021006)
      square-root impact, `Y * sigma * sqrt(participation)`. Below
      0.1% ADV: zero. Above 10% ADV: capped (model breakdown).
    - `borrow_charge` + `recall_probability` — ACT/360 daily accrual,
      recall risk scaled by rate (capped 5%). `BorrowTier` defaults:
      SP500 30bps / R1000 50bps / R2000 200bps / HTB skip.
    - `ibkr_tiered_commission` — per-share + min/max + SEC fee
      (sells only) + FINRA TAF + pass-through.
    - `compute_fill_cost` / `adjust_fill_price` — composite fill cost
      decomposition (spread + impact + commission), apply slippage to
      paper price.
   23 tests covering edge cases, threshold + cap, side-specific fees.
- `backtest_v2/execution_policy.py`: `ExecutionPolicy` enum
  (`SAME_BAR_CLOSE` / `NEXT_BAR_OPEN` / `NEXT_BAR_VWAP`), `PendingOrder`
  dataclass, `fill_price_for_policy`, `policy_introduces_lookahead`.
  7 tests.
- `quant_core/validation/stationary_bootstrap.py`:
  Politis-Romano 1994 (JASA 89:1303) stationary bootstrap with
  geometric-block resampling; Politis-White 2004 simplified block-length
  rule (`b ~ T^{1/3}`). `bootstrap_sharpe_ci` returns 95% percentile
  CI for annualized Sharpe — wider on autocorrelated returns than IID
  bootstrap, as required. 8 tests.
- `quant_core/validation/report_card.py`: `build_report_card` produces
  a 7-gate pass/fail audit per strategy. Gates: lower 95% CI on
  annualized Sharpe (>0.3), PBO (CSCV, <0.5), Deflated Sharpe (>0.95),
  walk-forward 12m positivity (>=75%), MinTRL (Bailey-LdP 2012, in
  years), cost-adjusted Sharpe (>0.3). `ReportCard.render()` emits
  markdown report card per PLAN.md §2.7. Status APPROVED iff every
  populated gate passes; BLOCKED otherwise. 6 tests.

**Modified modules:**

- `risk.py`: `RiskManager(__init__, ..., db_path=...)` —
  `_load_state()`/`_save_state()` persist session_start_net_liq,
  orders_today, orders_today_date to SQLite. Survives mid-day crashes.
  `last_updated` date used to invalidate stale session NL across
  calendar boundaries. 7 tests.
- `oms.py`: `submit()` and `modify()` call `assert_not_halted()` as
  the first gate, before normalisation, dry-run, or _authorize_send.
  Even dry-runs are blocked while halted. `cancel()` deliberately
  does NOT halt-gate (cancels reduce exposure; halted operators
  often want to flatten). `_require_idempotency_key` defense-in-depth
  assertion. 4 tests.
- `orders.py`: `TradeIntent` gains `client_order_id: str` field with
  default factory `uuid4().hex`. Empty/whitespace IDs rejected at
  `to_order_request()`. Routes to `OrderRequest.order_ref`.
- `broker/base.py`: `OrderRequest.normalized()` auto-fills `order_ref`
  with UUID4 when missing — defense-in-depth so production paths
  (LLM decision parser, raw broker callers) that historically passed
  None still emit an idempotent request. 8 tests.
- `quant_core/validation/pbo.py`: **Bug fix.** CSCV `calculate_multi_strategy`
  was returning `mean(logits < 0)` — the COMPLEMENT of canonical PBO
  (Bailey-Borwein-LdP-Zhu 2017). Strategies that should have failed
  the PBO < 0.5 gate were being approved. Now correctly computes
  `mean(rank_OOS(best_IS) > N/2)`. On the noise sample in the tests the
  bug reported PBO ~0.13 (looks fine) when the right answer is ~0.87.
  4 correctness tests.
- `backtest_v2/engine.py` + `backtest_v2/models.py`: wire cost_model +
  ExecutionPolicy into the engine. New BacktestConfig fields:
  `cost_model_config` (None = legacy flat-bps; set = realistic
  decomposition), `execution_policy` (string-form for serialisation,
  default `'same_bar_close'` for back-compat), `default_borrow_rate_bps`.
  Pending-order machinery for non-look-ahead fills (queue on bar T,
  drain at start of bar T+1 _process_bar). Per-symbol rolling 22-bar
  OHLC + 20-bar volume + 60-bar return windows for spread / ADV / vol
  estimators. Borrow accrual on shorts, scaled by bars/day from
  `bar_size`. SAME_BAR_CLOSE emits a warning surfaced in
  `BacktestResults.warnings`. 5 end-to-end tests.

**Documentation:**

- `PLAN.md` (new at repo root): full enterprise refactor spec —
  phase plan, file-by-file change matrix, library + dependency
  decisions, test strategy, acceptance criteria for PR-to-main, risk
  register, 20-commit plan, 4-phase forward outline.
- `CLAUDE.md`: new commands and rules for PIT data, cost model, halt
  gate, mandatory client_order_id.

**Test counts by suite (post-refactor):**

| File | Tests |
| --- | --- |
| test_pit_store.py | 13 |
| test_universe.py | 8 |
| test_corporate_actions.py | 5 |
| test_cost_model.py | 23 |
| test_execution_policy.py | 7 |
| test_risk_persistence.py | 7 |
| test_pbo_correctness.py | 4 |
| test_stationary_bootstrap.py | 8 |
| test_oms_halt_gate.py | 4 |
| test_oms_idempotency.py | 8 |
| test_backtest_engine_realistic.py | 5 |
| test_report_card.py | 6 |
| test_migration.py | 11 |
| **Total new** | **109** |

(Pre-existing 1054 still pass — 4 ATLAS tests excluded due to
unrelated `SelectiveSSM` import error on `main`.)

**Acceptance gates (per PLAN.md §6):**

| Gate | Status |
|---|---|
| All pre-existing tests pass | yes (1054/1054) |
| All new tests pass (>=90% coverage on new modules) | yes (109/109) |
| `import trading_algo` clean on fresh venv | yes |
| Halt assertion enforced at oms.submit | yes |
| Validator wireable into orchestrator with `n_trials` from grid | yes (build_report_card API) |
| No silent fallback to forward-adjusted prices | yes (AdjustmentEngine query-time) |
| CHANGELOG entry written | yes (this entry) |

The remaining gates from PLAN.md (PIT-store full migration, reference
baseline run, orchestrator hookup of report card per backtest run) are
deliverables for the post-merge Phase-2 cull effort.

## 2026-04

### Unreleased — Wave T1: enterprise hardening (agent-first infrastructure)

Back-port of `kite-algo`'s Wave 1 hardening, adapted for IBKR. ~4,415 LOC
added (new modules + tests). 572 → 830 tests (+258), zero regressions.
Porting roadmap produced by cross-repo feasibility study; P0 items here.

**New modules** (all under `trading_algo/`):

- `config.py` (hardened): `_get_env_bool` is now STRICT — unknown values
  raise `EnvParseError` instead of silently defaulting. Closes the
  latent typo-disables-live-gate bug (a `TRADING_ALLOW_LIVE=tru` typo
  now crashes at startup, forcing the operator to notice). New
  `atomic_write_text(path, data, mode)` helper for future use (flex CSV
  dumps, contract cache, any cached state) — tempfile → `os.replace`
  with owner-only permissions.
- `exit_codes.py`: 15 enumerated codes (OK, GENERIC, USAGE, VALIDATION,
  HARD_REJECT, AUTH, PERMISSION, LEASE, HALTED, OUT_OF_WINDOW,
  MARKET_CLOSED, UNAVAILABLE, INTERNAL, TRANSIENT, TIMEOUT, SIGINT).
  `classify_exception` maps our own IBKR exceptions (`IBKRConnectionError`
  → UNAVAILABLE, `IBKRRateLimitError` → TRANSIENT, etc.) + ib_async
  `errorCode` values: 1100/1101/1102 → UNAVAILABLE, 200 → VALIDATION,
  201/203/103 → HARD_REJECT, 162/165/420 → TRANSIENT, 354/430 →
  PERMISSION, 502/504 → AUTH. Handles attribute + string-scan extraction.
- `envelope.py`: `{ok, cmd, schema_version, request_id, data, warnings,
  meta}` per command. 26-char Crockford-base32 ULID request IDs;
  `TRADING_PARENT_REQUEST_ID` propagates for nested agent workflows.
  `TRADING_NO_ENVELOPE=1` backwards-compat shim.
- `errors.py`: `emit_error(exc, env=...)` writes a single structured
  stderr JSON with code / class / message / retryable / ib_error_code /
  field_errors / suggested_action. IBKR-flavored action hints ("reconnect
  TWS/Gateway", "check market-data subscription", "wait 10s for pacing").
  `with_error_envelope(cmd)` decorator.
- `halt.py`: sentinel at `data/HALTED` (override `TRADING_HALT_PATH`).
  `write_halt` / `clear_halt` / `assert_not_halted` / `parse_duration`.
  Malformed sentinels fail CLOSED ("assume halted"). Optional
  `--expires-in` (e.g. `1h`) auto-clears on next read. `HaltActive`
  classifies as exit code 11.
- `audit.py`: NDJSON audit log at `data/audit/YYYY-MM-DD.jsonl`
  (override `TRADING_AUDIT_DIR`). POSIX-atomic `O_APPEND` single
  `write()` — concurrent writes never interleave partial lines.
  Per-entry fields: ts / ts_epoch_ms / request_id / parent_request_id /
  cmd / args (secret-redacted) / exit_code / error_code / elapsed_ms /
  ib_order_id / perm_id / order_ref / account / strategy_id / agent_id.
  Shallow redaction for known credential-keyed values (api_secret,
  access_token, flex_token, password, etc.). 7-year retention default
  (SEC 17a-4 min is 6y; we use 7 for enterprise).
- `idempotency.py`: SQLite-backed `IdempotencyStore` at
  `data/idempotency.sqlite` (WAL). Records (cmd, request_json,
  first_seen_at_ms, result_json, completed_at_ms, exit_code,
  ib_order_id, perm_id, order_ref, request_id). `record_attempt` /
  `record_completion` / `lookup` / `find_by_order_ref` / `purge_older_than`.
  `derive_order_ref(key, prefix="TA", length=30)` — BLAKE2b-deterministic
  IBKR orderRef derivation so cross-process retries produce the same
  orderRef and orderbook-based dedup works.
- `broker/idempotent_placer.py`: `IdempotentOrderPlacer` wraps any
  broker's `place_order`. Before placing, queries `ib.openTrades()` +
  `ib.reqCompletedOrders()` for an order whose `orderRef` matches our
  derived value. If found → return existing Trade state; NEVER
  re-transmit. If lookup itself fails →
  `IBKROrderbookLookupError` (classified as UNAVAILABLE/retryable):
  agent must reconcile before retrying. The agent-crash double-fill
  defense.
- `cli_runner.py`: shared `run_command(args)` wrapper. Every top-level
  CLI invocation: mint request_id, capture redacted args, execute
  handler, classify exceptions via `exit_codes.classify_exception`, emit
  structured stderr JSON on failure, write exactly one audit line
  per invocation (success OR failure), propagate
  `TRADING_STRATEGY_ID` / `TRADING_AGENT_ID` / `TRADING_PARENT_REQUEST_ID`.
  Audit I/O failure never crashes the command.

**Wiring into existing CLIs**:

- `cli.py`, `ibkr_tool.py`, `flex_tool.py` `main()` now all route through
  `cli_runner.run_command`. Every invocation is audited, every exception
  becomes a structured stderr JSON, every exit code is classified.
- Halt guards on every write command: `_cmd_place_order`,
  `_cmd_place_bracket`, `_cmd_cancel_order`, `_cmd_modify_order`,
  `_cmd_run` in `cli.py`; `cmd_place`, `cmd_combo`, `cmd_cancel`,
  `cmd_cancel_all` in `ibkr_tool.py`. Read commands unchanged — agents
  can still query state during a halt.
- `cli.py place-order --idempotency-key KEY`: durable replay via
  `IdempotencyStore` + BLAKE2b→orderRef derivation; IBKR broker uses
  `IdempotentOrderPlacer` for the orderbook pre-check. Same key across
  retries → stored result is replayed, `place_order` never re-transmits.
- `cli.py halt` + `resume` subcommands: `halt --reason "..."
  [--by ...] [--expires-in 1h]`; `resume --confirm-resume` (distinct
  from `--yes` so an accidentally-replayed `halt` can't undo itself).

### Unreleased — IBKR CLIs + edge validation + ATLAS v7

- **2026-04-14** `47cf38c` Add project trading rules (CLAUDE.md): paper/live port conventions, IBKR API usage rules, risk limit policy, self-improvement log.
- **2026-04-14** `8b0b7fc` ATLAS v7: new model architecture (attention_v7, backbone_v7, config_v7, fusion_v7, model_v7, vsn_v7) + fast_env, fast_hindsight, MLX model + training scripts for v3–v7 including IBKR curriculum and R3000 data pipeline.
- **2026-04-14** `944c85c` Add edge validation infrastructure: statistical pipeline for candidate futures day-trading patterns (ORB, gap fade, VWAP reversion) with MFE/MAE excursion analysis, probabilistic/deflated Sharpe, Monte Carlo permutation, walk-forward stability, regime-conditional testing.
- **2026-04-14** `cbcbe3b` Add comprehensive IBKR data CLI (`trading_algo.ibkr_tool`, 46 commands: accounts, positions, PnL streaming, quotes with greeks, chains, depth, realtime bars, tick-by-tick, history, fundamentals, news, scanner, executions, whatIf preview, combo orders, FX, histogram, head timestamp) and Flex Web Service CLI (`trading_algo.flex_tool`, 31 commands: send+poll+cache, then parse every FlexQueryResponse section with per-section filters plus PnL-by-symbol/account aggregation).
- **2026-04-14** `b943b5e` chore(gitignore): exclude ATLAS data caches, checkpoints, Flex XML exports (13 GB+ of local state kept off origin).
- **2026-04-02** `0b2ad38` ATLAS curriculum training: regime-adaptive behavior achieved.
- **2026-04-01** `40bb7db` ATLAS v2: fix training pipeline, BSM-based environment + evaluation.

## 2026-03

- **2026-03-29** `07d6f98` Complete ATLAS training pipeline: PPO, EWC, inference, validation.
- **2026-03-29** `3708788` Add ATLAS model: hybrid Mamba-SSM + Cross-Attention trading transformer.
- **2026-03-28** `5c5952a` Evolve options strategies: hybrid regime, defined-risk, live trading, monitoring.
- **2026-03-28** `2eeaaac` Merge pull request #22 from mahimn01/options-income-strategies.
- **2026-03-25** `9704cd8` Add options income strategies: Wheel, PMCC, and Enhanced Wheel.
- **2026-03-20** `3923807` Merge pull request #21 from mahimn01/paper-live-port-flags.
- **2026-03-20** `c33f1d4` Add `--paper` and `--live` CLI flags for quick port switching.
- **2026-03-17** `6866b57` Merge pull request #20 from mahimn01/live-account-safety-guards.
- **2026-03-17** `6a5ddce` Add live account support with multi-layer safety guards: `TRADING_ALLOW_LIVE`, `--allow-live`, interactive YES confirmation on every mutating call, callback architecture.
- **2026-03-15** `86e2a1b` Merge pull request #19 from mahimn01/ibkr-market-scanner.
- **2026-03-15** `ca86100` Add IBKR market-wide scanner for dynamic stock discovery.
- **2026-03-05** `232de76` Merge pull request #18 from mahimn01/upgrade-ib-async.
- **2026-03-05** `ced7a72` Upgrade `ib_insync` → `ib_async` (actively maintained fork).
- **2026-03-03** `4a0305a` Merge pull request #17 from mahimn01/enterprise-backtest-v2.
- **2026-03-03** `e03600d` Comprehensive README, updated backtest results, project config.
- **2026-03-03** `6fa7277` Add crypto alpha multi-edge trading system (9 edges, enterprise runner).
- **2026-03-03** `f0bc519` Enterprise backtest: next-bar-open execution, VWAP tracking, shared metrics.
- **2026-03-02** `fa874ff` V11: vol-gated intraday signals, parallel execution, trailing stop infrastructure (#16).

## 2026-02

- **2026-02-26** `5e0c1ed` Fix Sortino ratio double-annualization in backtest_runner.
- **2026-02-26** `eaa7b68` Fix PairsTrading `IndexError` when price arrays have different lengths (#15).
- **2026-02-26** `fcff829` Merge pull request #14 from mahimn01/claude/phase4-5-ml-validation.
- **2026-02-26** `163dfac` 10-year enterprise backtest: IBKR data + validated results.
- **2026-02-25** `9fe65c4` Merge pull request #13 from mahimn01/claude/phase4-5-ml-validation.
- **2026-02-25** `ee8a1a2` Fix 5 metric bugs, add institutional metrics, build 10yr enterprise backtest.
- **2026-02-25** `f2df007` Merge pull request #12 from mahimn01/claude/phase4-5-ml-validation.
- **2026-02-25** `dfaa518` Phase 4-5: ML signal framework, walk-forward validation, critical bug fixes.
- **2026-02-19** `2e344bc` Merge pull request #11 from mahimn01/claude/volatile-backtest-results.
- **2026-02-19** `7674d8f` Add volatile backtest suite, results, and IBKR cached data.
- **2026-02-18** `7c06d83` Merge pull request #10 from mahimn01/claude/backtest-fixes.
- **2026-02-18** `9d2e25d` Fix 6 critical backtest bugs; add comprehensive strategy backtest suite.
- **2026-02-18** `108cd3c` Merge pull request #9 from mahimn01/claude/novel-pattern-discovery-engine.
- **2026-02-18** `bac9713` Novel pattern discovery engine: 8 strategy modules, 4 adapters, full integration.
- **2026-02-18** `6708a41` Fix Sharpe calculation for zero-variance edge case.
- **2026-02-18** `1436ebe` Merge pull request #8 from mahimn01/claude/market-pattern-discovery-ZNxBU.
- **2026-02-18** `07eea26` Fix Sharpe calculation for zero-variance edge case.
- **2026-02-09** `f385064` Merge pull request #7 from mahimn01/claude/analyze-algorithm-structure-A1kov.
- **2026-02-09** `edb5543` Phase 4-5: backtesting validation, walk-forward analysis, regime-adaptive allocation.
- **2026-02-09** `1e93f7a` Phase 3: research-backed alpha sources and portfolio vol management.
- **2026-02-09** `d90a604` Phase 2: multi-strategy portfolio controller with 4 strategy adapters.
- **2026-02-09** `81cb660` Phase 1: aggressive position sizing, Kelly criterion, leverage for 25-50% annual returns.
- **2026-02-07** `90a5fa0` Merge pull request #6 from mahimn01/claude/review-codex-algorithm-Fdd3c.
- **2026-02-07** `1b98eb0` Update review doc with implementation status for all 5 priorities.
- **2026-02-07** `b0a476d` Bridge `quant_core` into production Orchestrator with full infrastructure.
- **2026-02-07** `c69a2e2` Add review of Codex algorithm changes with next steps.
- **2026-02-03** `37ff979` Reconcile trade PnL with equity and fix daily stats marking.
- **2026-02-03** `80ea9b8` Fix backtest trade accounting and export reconciliation.
- **2026-02-03** `73c6f46` Improve return quality across orchestrator and quant engine.
- **2026-02-03** `8655948` Merge pull request #5 from mahimn01/algorithm/quantitative-framework-v2.
- **2026-02-03** `af64e6d` Add comprehensive quantitative trading framework.
- **2026-02-01** `a5eb774` Merge pull request #4 from mahimn01/feature/ibkr-speed-optimizations.
- **2026-02-01** `5deee4c` Add enterprise-grade IBKR speed optimizations.
- **2026-02-01** `c65acc9` Fix graceful shutdown to handle Ctrl+C properly.
- **2026-02-01** `f7c37d8` Merge pull request #3 from mahimn01/feature/trading-dashboard.
- **2026-02-01** `e931d0c` Use real IBKR data for backtests, fix dashboard integration.

## 2026-01

- **2026-01-31** `08d46f4` Fix BacktestEngine usage and add comprehensive tests.
- **2026-01-31** `7e9270a` Fix `BacktestConfig` parameter name and make backtest panel scrollable.
- **2026-01-31** `54fa188` Add enterprise-level backtest system with dashboard integration.
- **2026-01-31** `933592e` Fix trades widget tab panes.
- **2026-01-31** `89d702f` Add enterprise-level trading dashboard with TUI interface.
- **2026-01-31** `2afc60d` Merge pull request #2 from mahimn01/claude/ai-async-trading-analysis-epxMW.
- **2026-01-31** `623bb37` Merge main into feature branch (keeping our changes).
- **2026-01-31** `01aab17` Reorganize repository: modularize Orchestrator and archive old code.
- **2026-01-30** `e8c955c` Fix division by zero after market close and add auto-stop.
- **2026-01-30** `92e3010` Add Orchestrator: multi-edge ensemble day trading system.
- **2026-01-27** `b9035c4` Fix division by zero after market close and add auto-stop.
- **2026-01-26** `a492cdf` Add multi-market support (NYSE, HKEX, TSE, LSE, ASX).
- **2026-01-26** `d2baa45` Add lunch break (12-1pm) to day trader time-of-day filters.
- **2026-01-26** `005908d` Upgrade `ChameleonDayTrader` to v2 with adaptive risk management.
- **2026-01-22** `d7546ec` Add AI-driven day trading stock selector with multi-factor analysis.
- **2026-01-22** `b901bdc` Add aggressive day trading system with intraday backtester.
- **2026-01-22** `be24813` Add data CSV files to gitignore.
- **2026-01-22** `5be7478` Add IBKR real data backtest for Chameleon Strategy.
- **2026-01-16** `4389798` Add Chameleon Strategy: adaptive alpha in both bull and bear markets.
- **2026-01-16** `49b20c7` Add realistic market simulation backtest.
- **2026-01-16** `93534d7` Add research-backed trading enhancements to RAT framework.
- **2026-01-15** `58b0a76` Merge pull request #1 from mahimn01/claude/ai-async-trading-analysis-epxMW.
- **2026-01-15** `8cdb8a3` Add IBKR data pull and RAT trading scripts.
- **2026-01-15** `bb7f10b` Add backtest runner and fix missing exports.
- **2026-01-15** `810c7fc` Add comprehensive RAT framework tests and fix 4 bugs.
- **2026-01-15** `30c2b69` Complete RAT framework: enterprise-grade quantitative trading system.
- **2026-01-15** `a7e89f6` Add RAT framework core modules: adversarial detector and alpha tracker.
- **2026-01-14** `25ff4cd` Add RAT: Reflexive Attention Topology — genuinely novel trading framework.
- **2026-01-14** `a6eb61e` Add critical analysis of how LLMs were used in trading research.
- **2026-01-14** `0c0aded` Add comprehensive Traditional vs AI trading analysis with profit verdict.
- **2026-01-14** `76cbb71` Add comprehensive AI async trading analysis and novel architecture proposal.
- **2026-01-14** `c798ed1` Gemini: fix duplicate thoughts, smarter search prefetch.

## 2025-12

- **2025-12-26** `a787b85` Upgrade Gemini chat TUI + function calling (streamed thought summaries, Google Search/URL context/code execution tools, structured outputs, official google-genai SDK, token-aware history compaction, explicit caching).
- **2025-12-26** `5b39cc7` Fix chat UI output for streamed JSON.
- **2025-12-26** `f608607` Fix Gemini SSE streaming parsing and chat fallback.
- **2025-12-26** `0227794` Harden chat against Gemini HTTP errors.
- **2025-12-26** `f96be53` Clarify Gemini Google Search grounding keys.
- **2025-12-26** `92fba74` Enforce Gemini 3 model for LLM features.
- **2025-12-26** `0c4a704` Add interactive Gemini streaming chat with OMS tools.
- **2025-12-26** `187410f` Add optional Gemini LLM trader loop.
- **2025-12-24** `e8b67d1` Add IBKR historical export + deterministic backtests.
- **2025-12-24** `864ca9c` Remove README next steps.
- **2025-12-24** `6b3d66c` Initial IBKR paper OMS skeleton.
