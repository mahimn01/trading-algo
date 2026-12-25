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

Run that check with `python -m trading_algo.ibkr_tool constitution-check`. It remembers the account, so give `place-order` the same one with `--account`. Nothing runs the check for the trading loops. While the setting is on, they can't send any orders.

The trading loops also check every order against limits on its size, the position, leverage, margin and the day's loss (`trading_algo/risk.py`). Single orders from `place-order` skip these limits.

## Stopping everything

`python -m trading_algo halt --reason "..."` writes the file `data/HALTED` in this project's folder, whichever folder you start the command from. While it exists, nothing here can place or change an order. A strategy that is already running, in `run.py` too, isn't asked for new decisions until `python -m trading_algo resume --confirm-resume` clears the file. Then it carries on from where it was.

One gap is left. If the halt starts in the moment between a decision and its order, the order is refused, but the strategy has already written the trade down and won't send it again. Look for `Intent rejected` in the log, or `Error` in what `run.py` prints, and sort that trade out by hand.

A halt doesn't cancel orders that are already open, but you can still cancel them while it is on:

- `python -m trading_algo cancel-order --broker ibkr --order-id 5` or `python -m trading_algo.ibkr_tool cancel --order-id 5` cancels one order.
- `python -m trading_algo.ibkr_tool cancel-all --yes --confirm-panic` asks Interactive Brokers to cancel every open order.

`ibkr_tool` connects to the live account unless you give it another `--port` (see below). If a command can't find your order, cancel it in Interactive Brokers' own app.

## Programs with different rules

- `python -m trading_algo.ibkr_tool` connects to port 4001 by default, which is the live account. It asks for `--yes` on every order instead of the settings above. The halt and the constitution check do apply to it.
- `run.py` and `python -m trading_algo.run_momentum_live` only trade on paper accounts, whatever the settings say. Apart from that they read the same settings, so they need `TRADING_LIVE_ENABLED=true` and follow `TRADING_CONSTITUTION_REQUIRED`. They want the token only if `TRADING_CONFIRM_TOKEN_REQUIRED=true`, and they skip the limits in `trading_algo/risk.py`. `run.py` sends nothing with `--dry-run` or `TRADING_DRY_RUN=true`. The other one has no dry run, so it doesn't start with `TRADING_DRY_RUN=true`.

## How to work with it

1. Develop with `TRADING_DRY_RUN=true`, and set `TRADING_DB_PATH` so that everything is logged.
2. Run `python -m trading_algo --paper paper-smoke` and check the log.
3. Set `TRADING_LIVE_ENABLED=true` only for the session where you want orders to go out.
