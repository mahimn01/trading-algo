# Trading System

## Stack
Python 3.11+, IBKR TWS API, asyncio, click CLI

## Commands
python -m trading_algo --help    # Show all commands
python -m trading_algo --paper   # Paper trading (port 4002)
python -m trading_algo --live    # Live trading (port 4001)
pytest                           # Run tests

# PIT data layer (Wave T5)
python scripts/migrate_to_pit.py --cache-dir <legacy> --pit-root <new> [--reconcile]

## Architecture
- Entry: trading_algo/cli.py
- Broker: trading_algo/broker/ibkr.py
- Config: trading_algo/config.py (TradingConfig with safety rails)
- Strategies: trading_algo/strategies/ (14 equity + 9 crypto)
- PIT data: trading_algo/data/ (PITStore, UniverseResolver, AdjustmentEngine)
- Cost model: trading_algo/backtest_v2/cost_model.py
- Validator: trading_algo/quant_core/validation/{pbo,stationary_bootstrap,report_card}.py

## Rules
- ALWAYS use IBKR TWS API first for live data before WorldMonitor or web searches
- Paper port: 4002, Live port: 4001 — NEVER mix these up
- IB Gateway runs 24/7 via IBC in tmux, auto-restart at 23:55 ET
- All risk limits enforced at config level, not strategy level
- Type hints on ALL function signatures
- --paper and --live are mutually exclusive CLI flags

### Wave T5 rules (enterprise foundation)
- **NEVER hardcode a symbol list for a backtest universe.** Use
  `UniverseResolver.get_universe('SP500', as_of=date(...))`. Hardcoded
  lists are survivorship-biased; the resolver enforces this with
  `SurvivorshipBiasError` unless `allow_dev=True` is set explicitly for
  exploratory work.
- **Bars in the PIT store are stored UNADJUSTED.** Apply splits at
  query time via `AdjustmentEngine.factor(internal_id, bar_date, as_of)`
  or `adjust_series`. Forward-adjusting at write time is permanently
  wrong — a future split silently rewrites every prior backtest.
- **Realistic backtests must set `BacktestConfig(cost_model_config=
  CostModelConfig(), execution_policy='next_bar_open')`.** The legacy
  flat-bps + same-bar-close defaults exist only for backwards
  compatibility with existing tests; they overstate Sharpe by ~50–150
  bps/year on liquid equity strategies.
- **Every order to the broker carries a `client_order_id`.**
  `TradeIntent` populates one via uuid4 default factory;
  `OrderRequest.normalized()` auto-fills if a caller bypasses
  TradeIntent. The OMS asserts non-empty before submit. If you ever
  see "OrderRequest.order_ref must be set", a caller is bypassing
  normalised — fix the caller, don't disable the assertion.
- **`oms.submit()` and `oms.modify()` are halt-gated.** Even dry-runs
  block while `data/HALTED` exists. `oms.cancel()` is intentionally
  NOT halt-gated (cancels reduce exposure). To cut all broker traffic,
  kill the IB Gateway process.
- **RiskManager state persists across restarts when `db_path` is set.**
  daily-loss circuit breaker and orders/day cap survive crashes. Never
  pass a fresh in-memory RiskManager to live; always wire it to the
  trading SQLite path so a 2 PM crash doesn't reset the day's risk
  budget.
- **Validator threshold gates (PLAN.md §2.7):** PBO < 0.5, DSR > 0.95,
  lower 95% CI on annualised Sharpe > 0.3, walk-forward 12m Sharpe > 0
  in >= 75% of windows, MinTRL <= years available, cost-adjusted Sharpe
  > 0.3. Run `build_report_card(...)` on every strategy before
  deployment; status must be `APPROVED`.

## Self-Improvement
After every bug fix or correction, add a rule here to prevent repeating it.

- **IBKR order submission requires explicit account on multi-account logins.** Error 435 "You must specify an account" fires silently within ~500ms of placeOrder when multiple accounts are linked. The `cmd_place`/`cmd_combo` now call `_resolve_account()` (checks --account → IBKR_ACCOUNT env → sole managed account, else fail loudly) and `_wait_for_order_ack()` (waits up to 15s for terminal/stable state instead of a blind 2s sleep). Never reintroduce blind post-placeOrder sleeps shorter than IBKR's rejection-notification window.
- **CSCV PBO formula must threshold at canonical N/2 OOS rank, not the inverted complement.** The bug returned `mean(logits < 0)` which is one minus the right answer (0.13 instead of 0.87 on the sample in `tests/test_pbo_correctness.py`). Fixed in `quant_core/validation/pbo.py`. If you ever rewrite a PBO routine, check its direction with a strategy that wins everywhere (PBO must be near 0) and an in-sample winner that loses later (PBO must be near 1). Don't use pure noise for this: with N=50 it averages about 0.5, and over 200 seeds single samples ran from 0.14 to 0.97. Reference: Bailey-Borwein-LdP-Zhu 2017, J. Comput. Finance 20(4).
- **A halt has to be checked in the broker and in every trading loop, not only in the commands.** Trading loops (`Engine`, `run.py`) send orders straight to `IBKRBroker`, so a check in the OMS or the CLI doesn't stop a loop that is already running. Every method in `broker/ibkr.py` that places or changes an order calls `assert_not_halted()` first and again right before sending. Refusing the order isn't enough, because strategies record a trade when they decide on it. After a refused sale they believe the position is gone, and the stop-loss never fires again. So a loop must not ask its strategy for anything while `is_halted()`. Use `ask_strategy()` from `strategy/base.py`. Tests: `tests/test_broker_halt_gate.py`, `tests/test_halt_pauses_loops.py`.
- **Copy `TradingConfig` with `dataclasses.replace`, never by listing its fields.** Five places listed them one by one and left out `constitution_required`. So `TRADING_CONSTITUTION_REQUIRED=true` did nothing in `python -m trading_algo`, while `ibkr_tool` obeyed it. Test: `tests/test_constitution_setting.py`.
- **A backtest decides only when every symbol's bar of that time is in.** `MultiStrategyBacktestRunner` decided after the first symbol's bar, so its orders in the other symbols filled at an open that lay before the close they were based on. Loop over time steps, not over single bars: fill the waiting orders at the opens, feed all the bars, then decide. To check it, change one symbol's close at time t. No fill at t may change. Test: `tests/test_backtest_runner_timing.py`.
- **Slippage goes against the trade, not against the position.** The runner took the sign from the signal's direction, so selling part of a long got a better price than the market's. Work out the trade first, then add slippage to a buy and take it off a sale. Test: `tests/test_phase4_5.py::TestBacktestRunner::test_slippage_goes_against_the_trade`.
- **A halt never refuses a cancel.** `cancel-order`, `cancel` and `cancel-all` checked the halt file, although a halt leaves open orders open. Cancelling only takes orders away. Placing and changing stay refused. Test: `tests/test_halt_guards_t1.py::TestCancelWorksWhileHalted`.
- **A default file location starts at the project folder, not at the current one.** `data/HALTED`, `data/idempotency.sqlite` and `data/audit` were looked up in the folder a command was started from. So a halt didn't reach a program started somewhere else, and a retry from another folder didn't find the first try. Use `Path(__file__).resolve().parents[1] / "data"`, as `halt.py` does. Tests: `..._is_the_same_from_every_folder` in `tests/test_halt_t1.py`, `tests/test_idempotency_t1.py` and `tests/test_audit_t1.py`.
- **Every program that can send orders reads the same settings.** `run.py` and `run_momentum_live` built their broker by hand, so `TRADING_LIVE_ENABLED`, `TRADING_DRY_RUN` and `TRADING_CONSTITUTION_REQUIRED` did nothing there. Before connecting, load `.env`, read `TradingConfig.from_env()`, call `_assert_ibkr_order_authorized()` and build the broker with `_make_broker()`, all from `cli.py`. That guard lets a dry run through, so the program must then really send nothing, whether the dry run comes from its flag or from `TRADING_DRY_RUN`. Tests: `tests/test_constitution_setting.py`.
- **Every trading loop checks its order against the written rules right before sending it.** Only the `constitution-check` command did that, so with `TRADING_CONSTITUTION_REQUIRED=true` the broker refused every order of a loop. Send `check_loop_order(broker, order, cfg)` from `constitution_live.py` instead of the bare order. An order that opens a position also needs `written_exit` (rule W5). Only state an exit that the program really carries out. Don't import `ibkr_tool` into a loop, because it loads `.env` and ends the program if `ib_async` is missing. Tests: `tests/test_constitution_loops.py`.
- **A closing order takes its size from the position it closes.** The wheel's live adapter asked the strategy for the number of contracts after the strategy had already dropped the option. So it bought back 1, or the number of its next trade. Put the number into the event that closes the position, and don't fall back to 1 when it is missing. Test: `tests/test_live_wheel_adapter.py`.
- **A strategy that sends real orders looks at the account before it decides.** The wheel counts every order as filled. So after a refused sale `wheel-live` bought back an option it never sold, and after a buy-back that didn't fill it sold the next one on top. The adapter compares `ctx.get_positions()` with what the strategy believes and sends nothing while they differ. In a dry run `get_positions` is None, because nothing is sent. An expired option only counts as gone once the account no longer shows it, because it can still be exercised that night. Test: `tests/test_live_wheel_adapter.py`.
- **Try a trading loop with the limits it really runs with.** `wheel-live` lives from selling options, but `default_risk_manager()` refuses every sale that leaves the account short, so it can't sell anything. Nobody noticed, because the tests asked the strategy directly and skipped the engine. It stays that way on purpose (25 December 2026), because the loop checks less than a sold option needs. Before anyone allows short sales there, the loop has to follow its orders until they are filled.
- **The deflated Sharpe ratio needs the Sharpe ratio per return, not per year.** Four places passed the yearly one together with the number of daily returns, so random returns with no skill came out as "SIGNIFICANT" about 45% of the time. For daily returns, divide the yearly one by √252 first. Test: `tests/test_ten_year_report.py`.
- **Cut symbols to the same dates, never to the same positions in the list.** TLT's prices start a month later than the others, so the same positions gave it other dates. `slice_bar_data` in `scripts/run_10yr_backtest.py` looks up the dates. Test: `tests/test_ten_year_report.py`.
- **A target weight is the final size, not an addition.** The controller's limits and the stock backtester added it to what was held. So a position near its limit couldn't shrink or turn round, and the ten-year result was far too high. A limit may stop a position from growing, never from shrinking or turning. Tests: `tests/test_backtest_runner_targets.py`, `tests/test_multi_strategy.py::TestPortfolioLimits`.
- **Never count with the length of a list that has a maximum.** The Orchestrator's price list stops at 500 bars, so the pause after a sale never ended and the strategy went silent after two weeks. Its market model got no new prices after bar 468 for the same reason, because the length of the full list is never a multiple of 78. Count with `state.bars_seen`. A strategy that goes silent raises no error, so count the signals of every strategy per year after a long backtest. Tests: `test_cooldown_ends_after_the_price_list_is_full` and `test_regime_model_gets_prices_after_the_price_list_is_full` in `tests/test_integration_e2e.py`.
- **A strategy that counts days needs one price a day.** Pairs, momentum, cross-asset, flow pressure and reversal keep a list of closes and count its entries as days. They got 5-minute bars, so momentum's 200-day average covered 2.6 days. Adapters of such strategies inherit from `DailyAdapter`, which hands over the first bar of each day and asks once a day. Daily bars give the same signals, which the NautilusTrader backtest needs. Test: `tests/test_daily_strategies.py`.
- **Commission is charged on the shares that existed at the time.** Prices adjusted for later splits turn the same money into more shares, 40 times more for Nvidia in 2016. Give the backtest runner the `splits`. When an order is cut for lack of cash, work out its commission after the cut. Test: `tests/test_backtest_runner_targets.py`.
- **A sale books the profit on its own shares.** Only complete exits were counted, and `backtest/metrics.py` guessed the rest by pairing the first buy with the first sale. The trade that closes shares now carries its `pnl`. Test: `tests/test_backtest_runner_targets.py`.
- **Compare with a benchmark at the same moments.** The ten-year script set its own returns, taken after the first bar of the day, against SPY's from close to close, so beta came out as 0.21 instead of 0.48. The table per year had the same mistake for longer. Take every number about SPY from `spy_returns_at()`. Test: `test_an_account_that_only_holds_spy_equals_it_in_every_table` in `tests/test_ten_year_report.py`.
- **Give Interactive Brokers a time with its time zone.** It reads a text without one as UTC, so a week asked for until 16:00 in New York ended at 11:00 or 12:00. Pass the aware `datetime` and let `ib_async` write it. Test: `tests/test_ten_year_report.py`.
- **Ask a day trader until the end of the day.** The ten-year script asked its strategies mostly at 09:30 and never after 15:20, so the Orchestrator never sold at 15:55 and kept its stocks overnight. With bars that carry their start time, set `bar_minutes`, so that a decision happens at the end of the bar. On a day without a price at 15:55 it can't sell, so it must not buy either. Tests: `tests/test_ten_year_report.py::test_the_orchestrator_is_asked_after_every_bar_of_a_full_day`, `tests/test_backtest_runner_timing.py::test_strategies_hear_the_time_at_the_end_of_the_bar`.
- **A stock that a strategy stops naming gets sold.** The controller took silence for "no change", and most strategies never say when they are done, so their positions stayed for good. `names_all_holdings` in `protocol.py` says which kind a strategy is. A strategy that can't decide raises an error, and what it holds stays. If it only names its entries, wrap it with `OpenTrades`. Tests: `tests/test_controller_targets.py`, `tests/test_open_trades.py`.
- **Add up what several strategies want in one stock.** Only the last wish counted, and an exit of one strategy sold the shares of the others. The controller keeps a list per strategy and works out one target from all of them. Test: `tests/test_controller_targets.py::test_an_exit_leaves_the_shares_of_the_other_strategies`.
- **An adapter hands over the weights that its strategy ends up with, for the stocks it was asked about.** Momentum's adapter built its own list from an earlier step. So it sold stocks that the strategy still wanted and went past the strategy's limits. Cross-asset and pairs traded funds that were only there for comparison. Tests: `test_the_signals_are_the_weights_the_strategy_ends_up_with`, `test_momentum_keeps_a_stock_that_takes_a_break` and `test_only_listed_symbols_are_traded` in `tests/test_daily_strategies.py`.
- **A limit cuts what is being added, never what is held and still wanted, and it comes last.** The cap on all positions sold stocks that were still wanted, and the scaling for volatility came after it and went above it. Tests: `test_a_full_portfolio_keeps_what_is_still_wanted` and `test_the_limits_come_after_the_volatility_scaling` in `tests/test_controller_targets.py`.
- **Never assume what an account is worth.** The controller began with a peak of $100,000, so an account below $60,000 looked like a loss of 40% and could never buy. Start with the first value the account reports. Test: `tests/test_controller_targets.py::test_a_small_account_starts_without_a_loss`.
- **A bar that was filled in has no volume, and its only price is the last close.** The loader filled gaps with a copy of the bar before, and the copies looked like real prices. An order could even fill at an open older than the close it was based on. A check for a complete day has to look at the volume. Test: `tests/test_ten_year_report.py::test_a_bar_that_was_filled_in_has_only_the_last_close`.
- **Subtract interest only where cash earns it.** The stock backtests pay none, but their Sharpe ratios subtracted 4.5% a year. Test: `tests/test_ten_year_report.py::test_no_interest_is_subtracted_because_cash_earns_none`.
- **No limit stops an order that only makes a position smaller.** The limits and the written rules counted for sales too, so after a day with a big loss a loop couldn't sell what was losing. `_only_closes()` in `risk.py` and `_held()` in `constitution_adapter.py` work this out from the account, never from a label or from what the strategy says. Test: `tests/test_closing_orders.py`.
- **Compare whole contracts, never just the symbol.** The limit on short positions added up all options on a stock, so a call in the account made room for the sale of a put. The written rules left out the currency and the multiplier, although Canadian receipts of US companies have the same symbol as the US stock. Use `same_contract()` from `instruments.py`. A stored check has to be written and looked up with the currency and the multiplier too. The broker's list of contracts it has looked up left out the multiplier, so an order for an option on 10 shares could go out for one on 100. Its key is the whole `InstrumentSpec` now. Tests: `tests/test_closing_orders.py`, `tests/test_constitution_loops.py::test_a_passed_check_only_counts_for_the_same_contract`, `tests/test_ibkr_optimizations.py::TestContractCache::test_cache_keeps_contracts_apart`.
- **A change of an order names the same contract and passes the same checks as a new one.** `modify_order` checked the stock that the change named, and then sent it out for the stock of the old order. In `llm-run`, changes also skipped the limits in `risk.py`. Compare Interactive Brokers' own contract numbers (`conId`), because an order for a future may name only the month. Of an order that is partly filled, the limits count the rest. Tests: `tests/test_ibkr_adapter_unit.py::TestIBKRAdapterUnit::test_a_change_stays_on_its_contract`, `tests/test_llm_trader.py::test_new_and_changed_orders_meet_the_limits`, `tests/test_constitution_loops.py::test_a_change_needs_a_check_of_its_own`.
- **A sold option is only part of a spread if the same order buys its protection.** The check of combined orders took any bought option of the same kind, even one that only closed an old position. After such a roll the new option stands alone. `is_in_a_spread()` counts what the order opens. The same option in two legs is refused, because each leg alone seems to close the same position. So is a ratio below 1, because selling less than nothing looked like closing. Tests: `tests/test_constitution_combo.py::test_a_sold_option_needs_a_bought_one_to_be_in_a_spread` and `test_parse_legs`.
- **A live loop sends the difference, follows its orders and sells only what it bought.** `run.py --multi-strategy` sent the full target again on every signal and never closed anything. `LivePortfolio` writes down the shares it bought, compares them with the account in every round, has one open order per stock and sends a closing order until the shares are gone. While the account value is missing it does nothing, because a lost connection also shows an empty account. Test: `tests/test_live_portfolio.py`.
- **Silence about a stock only means "sell" if every strategy could have asked for it.** After a restart `run.py --multi-strategy` sells what nobody asks for. If the prices of a stock didn't load, or fewer than the 200 days that momentum needs, nobody can ask for it. Leave such a stock out of the question and out of the orders. A strategy that fails can't ask either. While there is one in `controller.undecided`, what nobody asks for stays too. A limit can also swallow a wish. After a loss of 5% in a day no purchase goes out, so the wish for more of a stock looked like silence and the stock was sold. `controller.asked_for` has the wishes before the limits for the whole account. A strategy's own limit on the number of stocks comes earlier, so after a restart it can still push one out. Tests: `tests/test_live_portfolio.py::test_after_a_restart_a_stock_without_old_prices_is_not_touched`, `test_after_a_restart_nothing_is_sold_until_every_strategy_has_decided` and `test_after_a_restart_on_a_bad_day_it_keeps_what_the_strategies_want`.
- **Logging is off in the tests.** `tests/__init__.py` switches it off, so a test that reads the log first needs `caplog.set_level(...)`.
- **PyArrow nanosecond timestamps cap at year 2262.** `datetime(9999, 12, 31)` as a far-future bitemporal sentinel is out of range. Use `pa.timestamp('us')` (microsecond resolution, range to 294247) instead. Also strip tzinfo from datetimes before passing to pyarrow, or naive vs aware comparisons fail at read time.
