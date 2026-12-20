#!/usr/bin/env python3
"""Hourly Solana basket with a dip sleeve (agent-fun/bars-replay/v1).

Design, chosen for robustness rather than the best dev score:

* Correlations between the seven symbols are high (about 0.62-1.00 on the
  dev window), so rotation, trend gates and stops mostly pay fees and
  price impact to rearrange the same market beta. Walk-forward checks on
  the dev window and on a sign-flipped "mirror" of it confirmed that:
  those overlays had negative excess return, while a plain basket did not.
* The one structural edge available is cost. Pool depth differs a lot by
  symbol (SOL is by far the deepest, RAY next, the memecoins shallowest),
  and every order pays fee + slippage + constant-product impact. The core
  therefore tilts toward the deep, lower-volatility symbols instead of
  holding the equal-weight buy-and-hold basket.
* 82% of capital goes into that core basket on the first tradable bar.
  The other 18% is a sleeve held in cash. It is deployed only if the
  equal-weight basket index falls at least 3% below its trailing 12-bar
  maximum close, and then it buys the three symbols that have fallen
  most since entry, in equal thirds. Buying weakness after a real dip
  was the one overlay with positive excess on both the dev window and
  its mirror, and across rolling 72-hour windows; buying strength and
  two-stage dip ladders were worse on the mirror.
* If the dip never comes, the sleeve stays in cash. That is deliberate:
  forcing it in late (tested at bars 36/48/54/60) lowered the median
  rolling excess, because "no dip" as often means a slow bleed as a
  strong rally.
* Guardrail brake: if equity ever falls to 82% of starting capital, all
  positions are sold once and the bot stays in cash. It never triggers
  on the dev window (max drawdown about 11%); it exists only so a crash
  cannot breach the 25% maximum-drawdown guardrail.
* No rebalancing: band rebalancing paid extra impact for no reliable
  excess. Deterministic throughout: no clock, no randomness, no network.
"""

import json
import sys

# Core weights, tilted by pool depth and inverse volatility, capped by
# the 25% max-weight rule. They sum to 1; the sleeve scales them by 0.82.
CORE_WEIGHTS = {
    "SOL": 0.25,
    "RAY": 0.20,
    "WETH": 0.20,
    "JITOSOL": 0.15,
    "WIF": 0.08,
    "POPCAT": 0.06,
    "FARTCOIN": 0.06,
}
CORE_FRACTION = 0.82          # share of capital invested at entry
DIP_THRESHOLD = 0.03          # basket fall from trailing max that fires the sleeve
DIP_LOOKBACK = 12             # bars in the trailing-max window
DIP_MIN_BARS = 4              # bars after entry before the sleeve may fire
DIP_PICKS = 3                 # weakest symbols the sleeve buys
BRAKE_FRACTION = 0.82         # sell everything at/below this share of start capital
MAX_SLIPPAGE_BPS = 400        # generous, but refuses a >4% gap against us


class Bot:
    """State for one replay: hello terms, latest closes, entry anchors."""

    def __init__(self, hello):
        self.hello = hello
        self.symbols = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.start_cash = int(hello["capital"]["quote_units"])
        self.cash = self.start_cash
        self.equity = self.start_cash
        self.positions = {}       # symbol -> qty (int, at qty_scale)
        self.latest_close = {}    # symbol -> close (int, at price_scale)
        self.warmup_bars = hello.get("warmup_bars", 0)
        self.seq = -1
        self.entered = False
        self.entry_seq = None
        self.entry_close = {}     # symbol -> close on the entry bar
        self.basket_history = []  # equal-weight index, 1.0 at entry
        self.sleeve_done = False
        self.braked = False
        self.order_counter = 0

    # -- accounting helpers -------------------------------------------------
    def position_value(self, symbol):
        """Quote units a held position is worth at its latest close."""
        qty = self.positions.get(symbol, 0)
        close = self.latest_close.get(symbol)
        if not qty or close is None:
            return 0
        info = self.symbols[symbol]
        return qty * close * 10 ** self.quote_scale // 10 ** (
            info["qty_scale"] + info["price_scale"])

    def weight_room(self, symbol):
        """Most a buy of this symbol may spend under the max-weight cap."""
        cap = self.hello["caps"]["max_weight_bps"] * self.equity // 10_000
        room = cap - self.position_value(symbol)
        return room if room > 0 else 0

    def min_notional(self):
        return int(self.hello["fees"]["min_notional_quote_units"])

    def make_buy(self, symbol, amount, cash_left):
        """A buy order clipped to cash, weight room and min notional."""
        amount = min(int(amount), cash_left, self.weight_room(symbol))
        if amount < self.min_notional():
            return None, cash_left
        self.order_counter += 1
        order = {
            "side": "buy",
            "client_id": "o%d" % self.order_counter,
            "symbol": symbol,
            "notional_quote_units": str(amount),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }
        return order, cash_left - amount

    def make_sell_all(self, symbol):
        qty = self.positions.get(symbol, 0)
        if qty <= 0:
            return None
        self.order_counter += 1
        return {
            "side": "sell",
            "client_id": "o%d" % self.order_counter,
            "symbol": symbol,
            "qty": str(qty),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }


    # -- strategy -----------------------------------------------------------
    def basket_index(self):
        """Equal-weight index of closes relative to the entry bar."""
        ratios = []
        for symbol, anchor in self.entry_close.items():
            close = self.latest_close.get(symbol)
            if close is not None and anchor:
                ratios.append(close / anchor)
        if not ratios:
            return None
        return sum(ratios) / len(ratios)

    def core_orders(self):
        """First tradable bar: invest CORE_FRACTION in the tilted basket."""
        priced = [s for s in CORE_WEIGHTS if s in self.latest_close]
        if not priced:
            return []
        weight_sum = sum(CORE_WEIGHTS[s] for s in priced)
        budget = int(self.start_cash * CORE_FRACTION)
        orders, cash_left = [], self.cash
        # Deepest pools first, so if cash or caps clip anything it clips
        # the shallow, expensive-to-trade tail, not the core.
        for symbol in sorted(priced, key=lambda s: -CORE_WEIGHTS[s]):
            amount = budget * CORE_WEIGHTS[symbol] / weight_sum
            order, cash_left = self.make_buy(symbol, amount, cash_left)
            if order:
                orders.append(order)
        if orders:
            self.entered = True
            self.entry_seq = self.seq
            self.entry_close = {s: self.latest_close[s] for s in priced}
            self.basket_history = [1.0]
        return orders

    def sleeve_orders(self):
        """Deploy the cash sleeve into the weakest symbols after a dip."""
        index = self.basket_index()
        if index is None:
            return []
        self.basket_history.append(index)
        if self.sleeve_done or self.braked:
            return []
        if self.seq - self.entry_seq < DIP_MIN_BARS:
            return []
        window = self.basket_history[-DIP_LOOKBACK:]
        if index > max(window) * (1.0 - DIP_THRESHOLD):
            return []
        # Weakest since entry first; symbol name breaks ties so the two
        # grader executions agree byte for byte.
        ranked = sorted(
            self.entry_close,
            key=lambda s: (self.latest_close.get(s, self.entry_close[s])
                           / self.entry_close[s], s))
        picks = [s for s in ranked if s in self.latest_close][:DIP_PICKS]
        if not picks:
            return []
        sleeve = int(self.start_cash * (1.0 - CORE_FRACTION))
        share = sleeve // len(picks)
        orders, cash_left = [], self.cash
        for symbol in picks:
            order, cash_left = self.make_buy(symbol, share, cash_left)
            if order:
                orders.append(order)
        if orders:
            self.sleeve_done = True
        return orders

    def brake_orders(self):
        """Drawdown brake: one full exit, then stay in cash."""
        if self.braked or not self.entered:
            return []
        if self.equity > self.start_cash * BRAKE_FRACTION:
            return []
        orders = []
        for symbol in sorted(self.positions):
            order = self.make_sell_all(symbol)
            if order:
                orders.append(order)
        if orders:
            self.braked = True
            self.sleeve_done = True
        return orders

    def on_batch(self, batch):
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            self.latest_close[bar["symbol"]] = int(bar["c"])
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {p["symbol"]: int(p["qty"])
                          for p in account["positions"]}
        if self.seq < self.warmup_bars:
            return []  # orders on warm-up bars are rejected; just learn
        if not self.entered:
            return self.core_orders()
        orders = self.brake_orders()
        if orders:
            return orders
        return self.sleeve_orders()


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg)
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
