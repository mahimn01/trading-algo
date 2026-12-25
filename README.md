# trading-algo

This is the code I use to research trading ideas and to trade US stocks and options through Interactive Brokers. There is also a backtester for crypto futures.

A backtest shows how an idea would have done in the past. It is easy to fool yourself with one, because if you try enough ideas, some will look good by luck. So the part I care about most is the check that comes after the backtest.

## The check

Here are 50 strategies with no skill at all. Their daily returns are random numbers, and this keeps the best one:

```python
import numpy as np
from trading_algo.quant_core.validation.report_card import build_report_card

grid = np.random.default_rng(0).normal(0, 0.01, (1260, 50))  # five years, 50 strategies
best = grid[:, (grid.mean(axis=0) / grid.std(axis=0)).argmax()]

card = build_report_card(strategy_name="best_of_50_random", returns=best, n_trials=50,
                         trial_grid=grid, cost_adjusted_returns=best - 0.0001)
print(round(card.point_sharpe, 2), card.status)
```

```
1.07 BLOCKED
```

The number is its Sharpe ratio, which is the return divided by how much it swings. On its own, 1.07 would look like a decent strategy. The check is told that 50 were tried, and blocks it. Over 200 different seeds the best one averages 1.00, and the check blocks it every time.

A strategy has to pass every one of these:

| Check | It has to be | What it catches |
|---|---|---|
| Deflated Sharpe ratio | above 0.95 | The best of many tries, like the one above |
| Low end of the 95% range for the Sharpe ratio | above 0.3 | A result that could easily be close to zero |
| Probability of backtest overfitting (PBO) | below 0.5 | Settings that win on one part of the data and lose on the rest |
| 12-month windows with a positive Sharpe ratio | at least 75% | One good year carrying all the others |
| Minimum track record length | no longer than the data | Too little history to tell |
| Sharpe ratio after higher trading costs | above 0.3 | Profits that fees and slippage would eat |

There are 22 reports in [`validation_reports/`](validation_reports): 18 blocked and 4 passed. That sounds stricter than it is, so here is what is in them. One blocked result is saved under two names. In two others the strategy never made a trade, because the $10,000 test account can't buy 100 shares of SPY or QQQ. One of the passes is a fake that I gave a hint of future returns, to make sure the check can also say yes. That leaves 18 real tests, 15 blocked and 3 passed.

The three that passed all sell options on the S&P 500. They earn a little most months and can lose a lot in a crash, so passing doesn't make them safe. Their option prices were also worked out with a formula from the VIX, an index of how much the market is expected to move. Real quotes could give a different result.

## How the strategies are doing

Far worse than just holding the market. From 2016 to February 2026 SPY, a fund that follows the S&P 500, gained 237%. Five of the stock strategies together came nowhere near that. They beat it in two of the ten full years, 2018 and 2022, when SPY itself lost money.

I'm not giving the exact number, because this page has had two wrong ones. It said 151%, and then 71% for an hour. So far I've found six mistakes. These five are fixed:

- The backtester saw a little of the next day's prices.
- It got slippage backwards when it sold part of a position.
- A position near its limit couldn't shrink or turn round when a strategy asked for it.
- It charged commission on too many shares, up to 40 times too many for Nvidia.
- The Orchestrator strategy stopped trading for good after two weeks.

The sixth isn't fixed yet. The test runs at the wrong pace for all five strategies. Four were written for one price a day and get one every five minutes, so the 200-day average in the momentum strategy covers less than three days. The fifth, the Orchestrator, is a day trader that sells everything at 15:55. The test never asks it at that time, so it keeps its stocks overnight. The [full report](backtest_results/10yr_validated_report.txt) still has this mistake in it.

The result also hangs on small things. It comes out more than ten points lower with slippage of 0.03% instead of 0.02%, or when the trading day starts at 09:35 instead of 09:30.

The nine crypto strategies did worse than holding Bitcoin in my last run, from March 2026. I don't trust that result either, because the crypto backtester still has mistakes ([Known issues](#known-issues)).

Neither group has a report from the check yet.

## What's inside

| Piece | Where | What it does |
|---|---|---|
| The check | `trading_algo/quant_core/validation/` | The six tests above |
| Stock strategies | `trading_algo/multi_strategy/` | 15 strategies behind one controller, such as momentum, reversal, pairs and opening range |
| Options strategies | `trading_algo/quant_core/strategies/options/` | Ways to earn from selling options: the wheel, PMCC, jade lizard, put spreads and others |
| Crypto strategies | `crypto_alpha/` | 9 strategies on perpetual futures and their own backtester. Prices come from Binance. It can't place orders |
| Point-in-time data | `trading_algo/data/` | Works out which stocks were in an index on a given day, and what prices looked like before later splits, so a backtest can't see the future. You have to load the index history yourself |
| NautilusTrader backtests | `scripts/nautilus_backtest.py` | Runs three of the stock strategies on a second, independent engine. Needs `requirements-nautilus.txt` |
| Broker command line | `trading_algo/ibkr_tool.py` | 48 commands for quotes, option chains, history, scanners, orders and margin previews |
| Account reports | `trading_algo/flex_tool.py` | 30 commands for statements, profit and loss, cash and dividends |
| ATLAS | `trading_algo/quant_core/models/atlas/` | A deep-learning trader. The check blocked it |
| Gemini trader | `trading_algo/llm/` | A chat and a trading loop. I stopped letting it pick trades, because [the research doesn't support it](docs/TRADITIONAL_VS_AI_TRADING_VERDICT.md) |
| RAT | `trading_algo/rat/` | Experiments |

## The backtester

The whole system is worthless if the backtests lie, so it got a lot of attention.

- A signal on one bar is filled at the next bar's open, not at the price that produced it.
- Trades pay $0.0035 a share in commission and 0.02% in slippage. In the ten-year test an order costs at least 35 cents, and shares are counted as they were before later splits.
- The ten-year test also runs 14 stretches of half a year on their own, each from a fresh start, so one lucky stretch can't hide the rest.
- The crypto backtester also charges funding at the hours the exchanges do, and closes a position that runs out of margin.

It gets tested too. [`fraud_detection.py`](crypto_alpha/scripts/fraud_detection.py) replaces the crypto signals with coin flips, which should make nothing, and doubles the costs, which should hurt. If the coin flips make money or the extra costs don't hurt, the backtester is lying. It also reverses every trade, which should lose money if the strategies are any good.

Three of the stock strategies can also be run on NautilusTrader, a separate engine. On a single stock, with slippage turned off, the two agree trade for trade, leaving out trades of less than one share. For Apple from 2016 to 2026 that was 1,263 trades ([changelog](CHANGELOG.md)). Runs with several stocks haven't been compared yet.

## Install

You need Python 3.11 or newer.

```bash
git clone https://github.com/mahimn01/trading-algo
cd trading-algo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run it

These need no broker account. They download their prices from Binance the first time:

| Command | What it does |
|---|---|
| `python crypto_alpha/scripts/deep_analysis.py` | Backtests the crypto strategies |
| `python crypto_alpha/scripts/fraud_detection.py` | Runs the coin-flip tests |

The stock prices aren't in the repo, because Interactive Brokers doesn't allow passing them on. With your own account and IB Gateway running, `python scripts/download_10yr_data.py` fetches them. For all 11 stocks and funds that takes about 18 hours, because the broker limits how fast you can ask. You can stop it and carry on with `--resume`. For Apple alone (`--symbols AAPL`) it takes about an hour and a half. Then these work:

| Command | What it does |
|---|---|
| `python scripts/validate_wheel.py --symbol AAPL` | Puts one options strategy through the check, in a few seconds |
| `python scripts/run_10yr_backtest.py` | Backtests five of the stock strategies from 2016 to 2026. Takes about 18 minutes with eight processes |

These need Interactive Brokers' TWS or IB Gateway running:

| Command | What it does |
|---|---|
| `python -m trading_algo --paper paper-smoke` | Checks the connection to a paper account, which trades with pretend money (IB Gateway, port 4002) |
| `python run.py --dry-run` | Watches the market and prints the trades it would make (TWS, port 7497) |
| `python scripts/validate_edge.py --symbols NQ ES` | Tests opening range, gap and VWAP patterns on futures |

Without `--dry-run`, and with `TRADING_LIVE_ENABLED=true`, `run.py` places orders on the paper account. It refuses to trade on a live one.

## Trading with real money

There are two command lines, and they behave differently.

`python -m trading_algo` refuses any account that isn't a paper account, unless you add `--live` or set `TRADING_ALLOW_LIVE=true`. It sends no orders to Interactive Brokers until `TRADING_LIVE_ENABLED=true` is set too. On a live account you then have to type `YES` for every order, change and cancellation.

`python -m trading_algo.ibkr_tool` connects to port 4001 unless you tell it otherwise, and that is the live account. It is mostly for reading. To place an order you have to add `--yes`.

Two more things apply to both:

- `python -m trading_algo halt --reason "..."` stops new and changed orders until you resume, including those of a strategy that is already running. You can still cancel orders.
- With `TRADING_CONSTITUTION_REQUIRED=true`, an order is refused unless it has just passed `constitution-check`, a list of 16 written rules. You run that check before a single order, and the trading loops run it themselves. Eleven of the rules can block an order and five only warn. One that blocks is that no more than half the account goes into a single theme, such as metals. This is off by default.

They apply to `run.py` as well. [docs/SAFETY.md](docs/SAFETY.md) has everything that is checked before an order goes out.

I keep IB Gateway running with IBC, which restarts it at 23:55 every night so that it survives Interactive Brokers' nightly disconnect.

## Known issues

- `wheel-live` can't sell anything at the moment. It makes its money by selling options, and the default limits in `trading_algo/risk.py` refuse every sale that leaves you short.
- `wheel-live` can't see whether an order was filled. So on the evening of every trading day it compares your account with what it thinks it holds. While the two differ it sells nothing, and it only buys back an option that the account really has. It sends that order once. If it doesn't fill, buy the option back yourself. Compare your positions at Interactive Brokers after every order.
- `wheel-live` doesn't reconnect after it loses IB Gateway, and the nightly restart probably cuts it off every time (not tested). When you start `wheel-live` again it has forgotten what it holds, and it needs 30 trading days of prices before its first order.
- `run.py --multi-strategy` sends the full order again each time a strategy repeats its signal, and it never closes a position. Use it only with `--dry-run`.
- Position limits per strategy don't do anything, because the controller never fills in `_strategy_positions`. Filling it in isn't enough. Most of the strategies never say when they are done with a stock, so in a test with a limit of three the strategy stayed stuck in its first three stocks.
- The crypto backtester has the same three mistakes that are now fixed in the stock one. It also counts the money in an open position as gone, and loses part of the profit when a position is cut or turned round. The coin-flip test can't notice that the backtester sees too much, because a coin flip knows nothing about prices.
- The prices for the ten-year test miss almost every Wednesday afternoon. The download script asked for the wrong hours. It is fixed, but the prices haven't been downloaded again.
- Pairs, momentum, cross-asset, flow pressure and reversal were written for one price a day. The ten-year test and `run.py --multi-strategy` give them one every five minutes, so what they count as a day is five minutes long. The ten-year test also asks its strategies mostly at 09:30 and never after 15:20, so the Orchestrator can't sell at 15:55 as it does in `run.py`.
- When two strategies want different sizes of the same stock at different times, only the last one counts. Their wishes aren't added up. When the Orchestrator sells a stock, it sells the other strategies' shares too.
- The other stock backtest scripts still charge commission on split-adjusted shares.
- `backtest_v2`, the newer engine, still fills at the same bar's close unless you set `execution_policy='next_bar_open'`. Without that, results come out too good.
- ATLAS training and two of the tests need the R3000 dataset, which isn't in the repo.
- Crypto funding data has gaps, depending on the exchange it comes from.
- Trailing stops are off. They lowered the Sharpe ratio in every setup I tested, but that was before the stock backtester was fixed.

## Docs

- [How it fits together](docs/ARCHITECTURE.md)
- [Day-to-day workflows](docs/WORKFLOWS.md)
- [The SQLite audit trail](docs/DB_SCHEMA.md)
- [The Gemini trader](docs/LLM_TRADER.md)
- [How research papers used LLMs to find trading signals](docs/HOW_LLMS_WERE_USED_IN_RESEARCH.md)
- [Changelog](CHANGELOG.md)

This is my own research, not investment advice.

[MIT licence](LICENSE).
