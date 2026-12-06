import time
import ccxt.async_support as ccxt


class AutonomousTradingAgent:
    """
    Professional Micro-Trading Agent for Binance (Paper Demo & Live Execution).
    Enforces strict institutional risk gates:
    - Only trades A+ setups (Conviction >= 78%, no FOMO traps)
    - Small fixed USDT size per trade (e.g., $15)
    - Mandatory Stop-Loss & Quick Scalp Take-Profit
    - Daily Drawdown Kill-Switch + Max Concurrent Trades Cap
    """

    def __init__(self):
        self.running = False
        self.mode = "PAPER"          # "PAPER" or "LIVE"
        self.market_type = "spot"    # "spot" or "future"
        self.api_key = ""
        self.api_secret = ""
        self.trade_usdt = 15.0       # Small micro-trade size ($15 default)
        self.max_open_trades = 3     # Never over-expose account
        self.min_conviction = 78     # Only high-probability setups
        self.daily_loss_limit = 30.0 # Auto-stop bot if daily loss hits $30
        self.leverage = 2            # Conservative 2x max if futures selected

        self.paper_balance = 1000.0
        self.daily_pnl = 0.0
        self.open_positions = []     # Active bot trades
        self.trade_history = []      # Closed trades log
        self.activity_logs = []      # Live agent brain feed

    def log(self, msg: str):
        ts = time.strftime("%H:%M:%S", time.gmtime())
        self.activity_logs.insert(0, f"[{ts} UTC] {msg}")
        self.activity_logs = self.activity_logs[:40]

    def configure(self, cfg: dict):
        self.mode = cfg.get("mode", self.mode).upper()
        self.market_type = cfg.get("market_type", self.market_type).lower()
        if cfg.get("api_key") is not None:
            self.api_key = cfg["api_key"].strip()
        if cfg.get("api_secret") is not None:
            self.api_secret = cfg["api_secret"].strip()
        self.trade_usdt = max(5.0, float(cfg.get("trade_usdt", self.trade_usdt)))
        self.max_open_trades = min(5, max(1, int(cfg.get("max_open_trades", self.max_open_trades))))
        self.min_conviction = min(95, max(65, int(cfg.get("min_conviction", self.min_conviction))))
        self.daily_loss_limit = max(5.0, float(cfg.get("daily_loss_limit", self.daily_loss_limit)))
        self.leverage = min(5, max(1, int(cfg.get("leverage", self.leverage))))
        self.log(f"Config updated: Mode={self.mode} ({self.market_type.upper()}), Size=${self.trade_usdt}/trade, MinWin={self.min_conviction}%")

    def start(self):
        if self.mode == "LIVE" and (not self.api_key or not self.api_secret):
            self.log("ERROR: Live mode requires Binance API Key & Secret!")
            return False, "Please enter Binance API Key & Secret first, or switch to PAPER mode."
        self.running = True
        self.log(f"AGENT STARTED in {self.mode} mode. Scanning A+ micro-setups...")
        return True, "Agent started successfully."

    def stop(self):
        self.running = False
        self.log("AGENT PAUSED by user.")
        return True, "Agent stopped."

    def _get_exchange(self):
        opts = {
            "apiKey": self.api_key,
            "secret": self.api_secret,
            "enableRateLimit": True,
            "options": {"defaultType": self.market_type}
        }
        return ccxt.binance(opts)

    async def process_market_tick(self, scanned_items: list):
        """
        Called automatically every 15 seconds with fresh live market scan data:
        1. Manages open positions (checks Take-Profit & Stop-Loss hits).
        2. Looks for new A+ micro-trade entries if slots are available.
        """
        if not self.running or not scanned_items:
            return

        # Daily Drawdown Kill-Switch Protection
        if self.daily_pnl <= -abs(self.daily_loss_limit):
            self.running = False
            self.log(f"KILL-SWITCH TRIGGERED: Daily loss limit (-${self.daily_loss_limit}) reached. Agent halted to protect capital.")
            return

        price_map = {item["symbol"]: item for item in scanned_items}

        # Step 1: Monitor & Close Open Trades on TP or SL
        remaining_positions = []
        for pos in self.open_positions:
            sym = pos["symbol"]
            live_item = price_map.get(sym)
            if not live_item:
                remaining_positions.append(pos)
                continue

            curr_price = float(live_item["price"])
            pos["current_price"] = curr_price
            side = pos["side"]
            entry = pos["entry"]
            qty = pos["qty"]

            if side == "LONG":
                pnl_usdt = (curr_price - entry) * qty
                hit_tp = curr_price >= pos["tp"]
                hit_sl = curr_price <= pos["sl"]
            else:
                pnl_usdt = (entry - curr_price) * qty
                hit_tp = curr_price <= pos["tp"]
                hit_sl = curr_price >= pos["sl"]

            pos["unrealized_pnl"] = round(pnl_usdt, 2)

            if hit_tp or hit_sl:
                reason = "TAKE-PROFIT HIT" if hit_tp else "STOP-LOSS HIT"
                await self._close_position(pos, curr_price, pnl_usdt, reason)
            else:
                remaining_positions.append(pos)

        self.open_positions = remaining_positions

        # Step 2: Hunt New A+ Micro-Trades if Open Slots Available
        if len(self.open_positions) >= self.max_open_trades:
            return

        active_syms = {p["symbol"] for p in self.open_positions}
        candidates = []

        for item in scanned_items:
            if item["symbol"] in active_syms:
                continue
            if item["conviction"] < self.min_conviction:
                continue
            if "LOSS WARNING" in item["whale_warning"] or item["side"] == "CHOPPY":
                continue
            if item["side"] == "BEARISH" and self.market_type == "spot":
                continue  # Spot can only take LONG setups
            candidates.append(item)

        candidates.sort(key=lambda x: x["conviction"], reverse=True)

        for cand in candidates[: (self.max_open_trades - len(self.open_positions))]:
            await self._open_position(cand)

    async def _open_position(self, item: dict):
        sym = item["symbol"]
        side = "LONG" if item["side"] == "BULLISH" else "SHORT"
        price = float(item["price"])
        if price <= 0:
            return

        # Quick Micro-Scalp TP (1.8% move) & Tight Whale-Safe SL (1.2% move)
        if side == "LONG":
            tp_price = round(price * 1.018, 6 if price < 1 else 4)
            sl_price = round(price * 0.988, 6 if price < 1 else 4)
        else:
            tp_price = round(price * 0.982, 6 if price < 1 else 4)
            sl_price = round(price * 1.012, 6 if price < 1 else 4)

        notional = self.trade_usdt * (self.leverage if self.market_type == "future" else 1)
        qty = round(notional / price, 5 if price > 1 else 1)
        if qty <= 0:
            return

        if self.mode == "LIVE":
            exchange = self._get_exchange()
            try:
                if self.market_type == "future":
                    await exchange.set_leverage(self.leverage, sym)
                order_side = "buy" if side == "LONG" else "sell"
                await exchange.create_market_order(sym, order_side, qty)
                self.log(f"LIVE ORDER EXECUTED: {side} {sym} @ {price} | Qty: {qty} | TP: {tp_price} | SL: {sl_price}")
            except Exception as e:
                self.log(f"LIVE ORDER FAILED ({sym}): {str(e)[:90]}")
                return
            finally:
                await exchange.close()
        else:
            if self.paper_balance < self.trade_usdt:
                self.log("PAPER BALANCE LOW: Insufficient demo USDT for new trade.")
                return
            self.paper_balance = round(self.paper_balance - self.trade_usdt, 2)
            self.log(f"PAPER TRADE OPENED: {side} {sym} @ {price} (${self.trade_usdt}) | WinWin: {item['conviction']}% | TP: {tp_price} | SL: {sl_price}")

        self.open_positions.append({
            "symbol": sym,
            "display": item["display"],
            "side": side,
            "entry": price,
            "current_price": price,
            "qty": qty,
            "margin": self.trade_usdt,
            "tp": tp_price,
            "sl": sl_price,
            "unrealized_pnl": 0.0,
            "opened_at": time.strftime("%H:%M:%S", time.gmtime())
        })

    async def _close_position(self, pos: dict, exit_price: float, pnl_usdt: float, reason: str):
        sym = pos["symbol"]
        if self.mode == "LIVE":
            exchange = self._get_exchange()
            try:
                close_side = "sell" if pos["side"] == "LONG" else "buy"
                await exchange.create_market_order(sym, close_side, pos["qty"])
            except Exception as e:
                self.log(f"LIVE CLOSE ERROR ({sym}): {str(e)[:80]}")
            finally:
                await exchange.close()
        else:
            self.paper_balance = round(self.paper_balance + pos["margin"] + pnl_usdt, 2)

        self.daily_pnl = round(self.daily_pnl + pnl_usdt, 2)
        self.trade_history.insert(0, {
            "display": pos["display"],
            "side": pos["side"],
            "entry": pos["entry"],
            "exit": exit_price,
            "pnl": round(pnl_usdt, 2),
            "reason": reason,
            "closed_at": time.strftime("%H:%M:%S", time.gmtime())
        })
        self.trade_history = self.trade_history[:30]
        self.log(f"{reason}: Closed {pos['side']} {pos['display']} @ {exit_price} | PnL: {'+' if pnl_usdt >= 0 else ''}${round(pnl_usdt, 2)}")

    async def close_all_now(self):
        for pos in list(self.open_positions):
            await self._close_position(pos, pos["current_price"], pos["unrealized_pnl"], "MANUAL PANIC CLOSE")
        self.open_positions = []
        self.log("ALL OPEN POSITIONS CLOSED MANUALLY.")

    def status(self):
        return {
            "running": self.running,
            "mode": self.mode,
            "market_type": self.market_type,
            "has_keys": bool(self.api_key and self.api_secret),
            "trade_usdt": self.trade_usdt,
            "max_open_trades": self.max_open_trades,
            "min_conviction": self.min_conviction,
            "daily_loss_limit": self.daily_loss_limit,
            "leverage": self.leverage,
            "paper_balance": self.paper_balance,
            "daily_pnl": self.daily_pnl,
            "open_positions": self.open_positions,
            "trade_history": self.trade_history,
            "logs": self.activity_logs
        }


AGENT = AutonomousTradingAgent()
