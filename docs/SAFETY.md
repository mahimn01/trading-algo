# Safety model

How this project decides whether an order may go out. It covers `python -m trading_algo`. The other programs are at the end, because they follow different rules.

## Paper accounts only, unless you say otherwise

When it connects, `IBKRBroker` reads the account numbers from Interactive Brokers. If any of them doesn't start with `DU`, which is how paper accounts start, it stops.

You can allow a live account with `--live`, `--allow-live` or `TRADING_ALLOW_LIVE=true`. Every order, change and cancellation then asks you to type `YES`. If nothing is set up to ask that question, the order is refused.

## What has to be true before an order is sent

1. `TRADING_LIVE_ENABLED=true`. This one is needed on paper accounts too.
2. `TRADING_DRY_RUN` is not `true`, and you didn't pass `--dry-run`.
3. There is no halt in place (see below).
4. `--confirm-token` matches `TRADING_ORDER_TOKEN`. The trading loops (`run` and `wheel-live`) always want this. Single orders want it only if `TRADING_CONFIRM_TOKEN_REQUIRED=true`.
5. If `TRADING_CONSTITUTION_REQUIRED=true`, the order has passed `constitution-check` in the last two minutes. Eleven of its 16 rules can block an order, and the other five only warn. This is off by default.

For a single order, or one you give in `chat`, run that check first with `python -m trading_algo.ibkr_tool constitution-check`. It remembers the account, the currency and an option's multiplier, so the order has to name the same ones (`--account`, `--currency` and `--multiplier` for `place-order`). If you leave the last two out, both take US dollars and 100 shares per option. One check is good for one order. But if you send the same order twice with the same `--order-ref`, both go out. The check doesn't cover the stop price, how long the order stays valid and whether it may trade outside market hours. An order that differs only in these goes out too.

A change of an order needs a check of its own. It also has to name the same contract as the order, with or without this setting. If a part of the order is already traded, the rules still count its full size, so a closing order can look as if it sold more than there is. Then cancel it and place a new one for the rest.

For several options in one order (`ibkr_tool combo`), the check looks at every option by itself. One that you sell counts as protected if the same order buys enough options of the same kind that don't end earlier, however far away their strike price is. None of the 16 rules looks at how much such a pair can lose, or whether you own the shares for a call that you sell.

The trading loops run the check themselves, on each order right before it goes out. If a blocking rule fails, or the data for one is missing, the order isn't sent and the reason is in the log. If your login has several accounts, set `IBKR_ACCOUNT` to the one you want to trade in. Otherwise the check can't tell which one an order is for, and refuses it.

One of the blocking rules wants a written exit for every order that opens a position. Only `run.py` states one. So with the setting on, the other loops can only close positions. A strategy of your own can state its exit in `TradeIntent.written_exit`.

The trading loops also check every order against limits on its size, the position, leverage, margin and the day's loss (`trading_algo/risk.py`). `llm-run` is the only one that changes orders, and it checks the part that is still open in the same way. So once a limit is reached, it can't make an open purchase smaller, only cancel it. Each change that goes out also counts as one of the day's orders. With the default settings they also refuse to sell a stock or an option that the account doesn't have. Another option on the same stock makes no difference, so the loops can't sell spreads or covered calls. Orders from `place-order`, `modify-order` and `chat` skip these limits.

An order that only makes a position smaller passes these limits and the 16 rules, even after a day with a big loss or when a price is missing. Otherwise a limit could keep you in a position that is losing money. The program works this out from the account and not from what a strategy says: it has to be exactly the same contract, and one account has to hold at least as many as the order sells or buys back. Such an order still counts towards the orders of the day. Some things to know about it:

- A halt, the settings above and the list of forbidden symbols (`symbol_deny_list`) still stop it. `llm-run` has one more limit on the size of an order, and that one counts here too.
- Selling shares that cover a call you have sold passes as well, and leaves the call uncovered. Buy the call back first.
- The check looks at what the account holds, not at orders that are still open. Two orders that each sell the same 100 shares both pass.
- Futures and currency pairs often aren't recognised, because Interactive Brokers describes the position differently from the order. For those the limits still count.
- If your login has several accounts, the limits let a sale pass as soon as one of them holds enough. At that point the order doesn't say which account it is for. The 16 rules do know the account, and only count what that one holds.

A strategy isn't told when its order is refused. It has usually written the trade down already and won't send it again, so after a refused sale it believes the position is gone. Look for these lines and sort the trade out by hand:

- `Intent rejected` in the log of `run`, `wheel-live` and `python -m trading_algo.autorun`
- `LLM order rejected` or `LLM order change rejected` in the log of `llm-run`
- `Failed to execute trade` in the log of `python -m trading_algo.run_momentum_live`
- `Error` or `Execution error` in what `run.py` prints

`run.py --multi-strategy` is different. It looks at its orders in every round, and a closing order that was refused goes out again until the shares are gone. A purchase that was refused waits until the strategies ask for that stock again.

## Stopping everything

`python -m trading_algo halt --reason "..."` writes the file `data/HALTED` in this project's folder, whichever folder you start the command from. While it exists, nothing here can place or change an order. A strategy that is already running, in `run.py` too, isn't asked for new decisions until `python -m trading_algo resume --confirm-resume` clears the file. Then it carries on from where it was.

One gap is left. If the halt starts in the moment between a decision and its order, the order is refused, but the strategy has already written the trade down and won't send it again. Look for the lines listed above and sort that trade out by hand.

A halt doesn't cancel orders that are already open, but you can still cancel them while it is on:

- `python -m trading_algo cancel-order --broker ibkr --order-id 5` or `python -m trading_algo.ibkr_tool cancel --order-id 5` cancels one order.
- `python -m trading_algo.ibkr_tool cancel-all --yes --confirm-panic` asks Interactive Brokers to cancel every open order.

The commands that cancel one order may not find an order that another program sent, such as a running strategy. Every program connects to Interactive Brokers under its own client number, and these commands only look at the orders of theirs. Use `cancel-all` or Interactive Brokers' own app for that order.

`ibkr_tool` connects to the live account unless you give it another `--port` (see below).

## Programs with different rules

- `python -m trading_algo.ibkr_tool` connects to port 4001 by default, which is the live account. It asks for `--yes` on every order instead of the settings above. The halt and the constitution check do apply to it.
- `run.py` and `python -m trading_algo.run_momentum_live` only trade on paper accounts, whatever the settings say. Apart from that they read the same settings, so they need `TRADING_LIVE_ENABLED=true` and follow `TRADING_CONSTITUTION_REQUIRED`. They want the token only if `TRADING_CONFIRM_TOKEN_REQUIRED=true`, and they skip the limits in `trading_algo/risk.py`. `run.py` sends nothing with `--dry-run` or `TRADING_DRY_RUN=true`. The other one has no dry run, so it doesn't start with `TRADING_DRY_RUN=true`.
- `run.py --multi-strategy` only trades shares that it bought itself. It lists them in `data/multi_strategy_<account>.json`, so it still knows them after a restart. If the account has another number of shares of a stock than the list says, it prints that and leaves the stock alone. So shares you had before are never sold. But it only knows the number of shares, so don't trade the same stocks by hand in that account (see [Known issues](../README.md#known-issues)). At the start it needs 5-minute prices and at least 200 daily prices of a stock. Otherwise it leaves that stock alone until the next start. After a restart it sells what its strategies wouldn't buy again, for example because one of them already has its maximum number of stocks. While a strategy fails it waits with that, because that one may still want the stock. But if another strategy asks for the same stock in the meantime, only that wish counts. Shares beyond it are sold at once, and the rest when that strategy gives the stock up. If you start it with other names after `--symbols`, it sells what it holds of the rest. If your login has several accounts, it trades in the first one.
- `wheel-live` can't sell options with the default limits, so it never trades. Read [Known issues](../README.md#known-issues) before you change them.

## How to work with it

1. Develop with `TRADING_DRY_RUN=true`, and set `TRADING_DB_PATH` so that everything is logged.
2. Run `python -m trading_algo --paper paper-smoke` and check the log.
3. Set `TRADING_LIVE_ENABLED=true` only for the session where you want orders to go out.
