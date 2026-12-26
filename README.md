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

Worse than just holding the market. In a backtest from 2016 to February 2026, five of the stock strategies together made 102%. SPY, a fund that follows the S&P 500, gained 235%. Neither number counts dividends.

They also took less risk. On average only about a third of the account was invested, and the rest was cash that earned nothing. Their worst drop was 10%, SPY's was 33%. They did better than SPY in two of the ten full years, 2018 and 2022, when SPY lost money. A third of the account in SPY would have made 55%.

I still don't think they are better than luck:

- **They fail the check.** I tried at least 18 setups on these prices. With that counted in, the deflated Sharpe ratio is 0.82 at most, and it has to be above 0.95.
- **All of the profit comes from one of them.** On its own, momentum made 120%. Three of the others lost money on their own, and the fourth made less than half a percent.
- **I picked the seven stocks when I already knew how they had done.** Nvidia is one of them. Always keeping a third of the account in equal parts of the seven, without any strategy, would have made 162%.

The [full report](backtest_results/10yr_validated_report.txt) has every year, and each strategy on its own.

This page has had two wrong numbers, 151% and then 71% for an hour. So far about twenty mistakes in the test have been found and fixed. The [changelog](CHANGELOG.md) lists them. Some of them:

- The backtester saw a little of the next day's prices.
- It got slippage backwards when it sold part of a position.
- Four of the strategies were written for one price a day and got one every five minutes. So the 200-day average in momentum covered less than three days.
- When a strategy stopped naming a stock, the backtester took that for "keep it", and kept it until something else sold it.
- The Orchestrator strategy stopped trading for good after two weeks.

The nine crypto strategies did worse than holding Bitcoin in my last run, from March 2026. I don't trust that result, because the crypto backtester still has mistakes ([Known issues](#known-issues)).

The deflated Sharpe ratio is only one of the six tests above. Neither the stock nor the crypto strategies have been through all six yet.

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

Three of the stock strategies can also be run on NautilusTrader, a separate engine. On a single stock, with slippage turned off, the two agree trade for trade. For Apple from April 2016 to April 2026 that was 1,585 trades with momentum and 1,158 with flow pressure ([changelog](CHANGELOG.md)). Runs with several stocks haven't been compared yet.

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
| `python scripts/run_10yr_backtest.py` | Backtests five of the stock strategies from 2016 to 2026. Takes 25 to 35 minutes with eight processes |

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

### Trading

- `wheel-live` can't sell options, so it never trades. The default limits in `trading_algo/risk.py` refuse every order that leaves you short. That stays, because my own rules for selling options are stricter than what this loop checks.
- `wheel-live` can't see whether an order was filled. So on the evening of every trading day it compares your account with what it thinks it holds. While the two differ it sells nothing, and it only buys back an option that the account really has. It sends that order once. If it doesn't fill, buy the option back yourself. Compare your positions at Interactive Brokers after every order.
- `wheel-live` doesn't reconnect after it loses IB Gateway, and the nightly restart probably cuts it off every time (not tested). When you start `wheel-live` again it has forgotten what it holds, and it needs 30 trading days of prices before its first order.
- `run.py --multi-strategy` has only been tried with a pretend broker and the prices of ten real days. It hasn't sent an order to Interactive Brokers yet.
- The strategies in `run.py --multi-strategy` forget their open trades when the program ends in the evening. So the next morning it sells everything they wouldn't buy again. When the market closes at 13:00, stocks that should be sold at 15:55 also stay until the next start.
- `run.py --multi-strategy` knows how many shares it bought, but not which ones are yours. So don't trade the same stocks by hand in that account, because it could sell your shares. If the number changes without it, through a trade of yours or a stock split, it leaves that stock alone until the number fits again. To take the stock over, first stop the program and check at Interactive Brokers that it has no open order for it. Then delete the stock from `data/multi_strategy_<account>.json`, and only then sell the shares. Otherwise both of you could sell them. Until you do this, the program's limits still count the old position.
- `run.py --multi-strategy` can send a sale twice if it is killed right after sending an order, or if Interactive Brokers shows an order or the new number of shares late. The account is then short that stock. So after a crash, look at Interactive Brokers for orders that are still open. Cancel them or wait until they are done before you start the program again. If the account is already short, stop the program, delete the stock from the file above and buy the shares back.
- `run.py` takes the account's value for US dollars. In an account kept in another currency, such as Canadian dollars, its positions get the wrong size. `--max-position` still caps each of them, at $10,000 unless you change it.

### Backtests

- The prices for the ten-year test miss almost every Wednesday afternoon. The download script asked for the wrong hours. It is fixed, but the prices haven't been downloaded again. The Orchestrator has to sell at 15:55, so the test doesn't let it trade on a day without that price. With the half days that makes 535 of 2,551 days.
- Cash earns no interest in the stock backtests, so their Sharpe ratios subtract none.
- The other stock backtest scripts still charge commission on split-adjusted shares.
- `backtest_v2`, the newer engine, still fills at the same bar's close unless you set `execution_policy='next_bar_open'`. Without that, results come out too good.
- The crypto backtester has the same three mistakes that are now fixed in the stock one. It also counts the money in an open position as gone, so its limits think that positions are bigger than they are, and it loses part of the profit when a position is cut or turned round. The coin-flip test can't notice that the backtester sees too much, because a coin flip knows nothing about prices. Its results are from March 2026 and older than the last changes to the controller.
- Crypto funding data has gaps, depending on the exchange it comes from.

### Strategies

- The limit on bought minus sold-short positions (`max_net_exposure`) isn't enforced.
- The opening range strategy (ORB) needs 1-minute bars. `run.py --multi-strategy` gives it 5-minute bars, and with those it never trades.
- The Orchestrator's model of the market phase learns once, from its first prices, and never again. Its average price by volume (VWAP) covers the last 500 bars. It should start again every morning.
- Pairs picks two stocks because they move together. It never tests whether the distance between them comes back, although it lives from that.
- Cross-asset has rules for when to sell that nothing calls. It sells when its signal is gone.
- Trailing stops are off. They lowered the Sharpe ratio in every setup I tested, but that was before the stock backtester was fixed.
- ATLAS training and two of the tests need the R3000 dataset, which isn't in the repo.

## Docs

- [How it fits together](docs/ARCHITECTURE.md)
- [Day-to-day workflows](docs/WORKFLOWS.md)
- [The SQLite audit trail](docs/DB_SCHEMA.md)
- [The Gemini trader](docs/LLM_TRADER.md)
- [How research papers used LLMs to find trading signals](docs/HOW_LLMS_WERE_USED_IN_RESEARCH.md)
- [Changelog](CHANGELOG.md)

This is my own research, not investment advice.

[MIT licence](LICENSE).
