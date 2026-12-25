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

For a single order, or one you give in `chat`, run that check first with `python -m trading_algo.ibkr_tool constitution-check`. It remembers the account, so the order has to name the same one (`--account` for `place-order`).

The trading loops run the check themselves, on each order right before it goes out. If a blocking rule fails, or the data for one is missing, the order isn't sent and the reason is in the log. If your login has several accounts, set `IBKR_ACCOUNT` to the one you want to trade in. Otherwise the check can't tell which one an order is for, and refuses it.

One of the blocking rules wants a written exit for every order that opens a position. Only `run.py` states one, and not with `--multi-strategy`. So with the setting on, the other loops can only close positions. A strategy of your own can state its exit in `TradeIntent.written_exit`.

The trading loops also check every order against limits on its size, the position, leverage, margin and the day's loss (`trading_algo/risk.py`). Single orders from `place-order` skip these limits.

A strategy isn't told when its order is refused. It has usually written the trade down already and won't send it again, so after a refused sale it believes the position is gone. Look for these lines and sort the trade out by hand:

- `Intent rejected` in the log of `run`, `wheel-live` and `python -m trading_algo.autorun`
- `LLM order rejected` or `LLM order change rejected` in the log of `llm-run`
- `Failed to execute trade` in the log of `python -m trading_algo.run_momentum_live`
- `Error` or `Execution error` in what `run.py` prints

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
- `run.py --multi-strategy` has known mistakes in the orders it sends, and `wheel-live` stands still after an order that didn't fill. Read [Known issues](../README.md#known-issues) before you use them.

## How to work with it

1. Develop with `TRADING_DRY_RUN=true`, and set `TRADING_DB_PATH` so that everything is logged.
2. Run `python -m trading_algo --paper paper-smoke` and check the log.
3. Set `TRADING_LIVE_ENABLED=true` only for the session where you want orders to go out.
