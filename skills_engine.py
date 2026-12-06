import asyncio
import ccxt.async_support as ccxt
import yfinance as yf
import pandas as pd
import numpy as np
import feedparser
import os
from anthropic import AsyncAnthropic

MARKETS = {
    "CRYPTO": [
        "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
        "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "SUI/USDT", "LINK/USDT",
        "TON/USDT", "NEAR/USDT", "APT/USDT", "PEPE/USDT", "RENDER/USDT"
    ],
    "PSX": [
        "OGDC.KA", "PPL.KA", "MARI.KA", "HUBC.KA", "LUCK.KA",
        "ENGRO.KA", "MEBL.KA", "MCB.KA", "UBL.KA", "SYS.KA",
        "TRG.KA", "PSO.KA", "FFC.KA", "EFERT.KA", "MTL.KA"
    ],
    "WORLD": [
        "NVDA", "AAPL", "MSFT", "TSLA", "META", "AMZN", "GOOGL",
        "AMD", "NFLX", "PLTR", "COIN", "MSTR", "XAUUSD=X", "NQ=F"
    ]
}

NEWS_FEEDS = {
    "CRYPTO": [
        "https://cointelegraph.com/rss",
        "https://www.coindesk.com/arc/outboundfeeds/rss/"
    ],
    "PSX": [
        "https://www.brecorder.com/feeds/pakistan",
        "https://www.dawn.com/feeds/business"
    ],
    "WORLD": [
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=^GSPC,^IXIC&region=US&lang=en-US",
        "https://www.cnbc.com/id/10000664/device/rss/rss.html"
    ]
}


def fmt_price(val: float) -> float:
    if val < 0.01:
        return round(val, 6)
    elif val < 5:
        return round(val, 4)
    return round(val, 2)


def compute_order_block_metrics(df: pd.DataFrame, symbol: str, market: str):
    """
    OrderBlock.com Institutional Engine + Retail Whale-Protection Risk Suite:
    - Exact Optimal Entry (50% Mean Threshold of OB)
    - Whale-Hunt Protected Stop-Loss (0.35 ATR buffer beyond OB/Liquidity)
    - Multi-Stage Take Profits (TP1 Breakeven Lock, TP2 Liquidity Pool, TP3 Runner)
    """
    if df is None or len(df) < 25:
        return None

    df = df.dropna().copy()
    close = df['Close'].values
    open_p = df['Open'].values
    high = df['High'].values
    low = df['Low'].values
    vol = df['Volume'].values if 'Volume' in df else np.ones(len(df))

    curr_price = float(close[-1])
    prev_close = float(close[-2])
    pct_change = ((curr_price - prev_close) / prev_close) * 100

    # 14-period ATR for Institutional Range & Whale Stop-Hunt Buffer
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1]))
    )
    atr = float(np.mean(tr[-14:])) if len(tr) >= 14 else float(np.mean(tr))
    if atr == 0:
        atr = curr_price * 0.01

    # Directional Strength Score (-10 to +10)
    raw_strength = (curr_price - prev_close) / atr
    strength_score = round(float(np.clip(raw_strength * 3.5, -10.0, 10.0)), 2)

    avg_vol = float(np.mean(vol[-20:-1])) if len(vol) > 20 else float(np.mean(vol))
    vol_ratio = round(float(vol[-1] / avg_vol), 2) if avg_vol > 0 else 1.0

    # Liquidity Pools (Buy-Side & Sell-Side)
    bsl = fmt_price(float(np.max(high[-20:-1])))
    ssl = fmt_price(float(np.min(low[-20:-1])))

    ob_type = "CHOPPY"
    ob_low = fmt_price(curr_price * 0.99)
    ob_high = fmt_price(curr_price * 1.01)
    entry_price = fmt_price(curr_price)
    stop_loss = ssl
    tp1 = bsl
    tp2 = bsl
    tp3 = bsl
    whale_warning = "Normal Flow"
    trap_status = "No Trap"

    # Whale Stop-Hunt Buffer (0.35 ATR extra cushion so market makers don't wick your SL)
    whale_buffer = atr * 0.35

    if strength_score >= 0.45:
        ob_type = "BULLISH"
        for i in range(len(df) - 2, max(len(df) - 12, 1), -1):
            if close[i] < open_p[i]:
                ob_low = fmt_price(float(low[i]))
                ob_high = fmt_price(float(high[i]))
                break

        entry_price = fmt_price((ob_low + ob_high) / 2.0)
        if curr_price > ob_high * 1.015:
            entry_price = fmt_price(ob_high)

        stop_loss = fmt_price(ob_low - whale_buffer)
        risk_per_unit = max(entry_price - stop_loss, atr * 0.25)

        tp1 = fmt_price(entry_price + (risk_per_unit * 1.5))
        tp2 = fmt_price(max(bsl, entry_price + (risk_per_unit * 2.5)))
        tp3 = fmt_price(entry_price + (risk_per_unit * 4.0))

        if low[-1] < ssl and close[-1] > ssl:
            trap_status = "SSL Swept (Whale Buy)"
            whale_warning = "SAFE: Whales already swept retail stops below SSL. High-probability long."
        elif ((curr_price - entry_price) / atr) > 1.8:
            whale_warning = "DANGER (FOMO TRAP): Price extended! Do NOT market buy—wait for pullback to Entry Zone."
        else:
            whale_warning = "CLEAN: Enter on limit inside OB zone; move SL to Entry once TP1 hits."

    elif strength_score <= -0.45:
        ob_type = "BEARISH"
        for i in range(len(df) - 2, max(len(df) - 12, 1), -1):
            if close[i] > open_p[i]:
                ob_low = fmt_price(float(low[i]))
                ob_high = fmt_price(float(high[i]))
                break

        entry_price = fmt_price((ob_low + ob_high) / 2.0)
        if curr_price < ob_low * 0.985:
            entry_price = fmt_price(ob_low)

        stop_loss = fmt_price(ob_high + whale_buffer)
        risk_per_unit = max(stop_loss - entry_price, atr * 0.25)

        tp1 = fmt_price(entry_price - (risk_per_unit * 1.5))
        tp2 = fmt_price(min(ssl, entry_price - (risk_per_unit * 2.5)))
        tp3 = fmt_price(entry_price - (risk_per_unit * 4.0))

        if high[-1] > bsl and close[-1] < bsl:
            trap_status = "BSL Swept (Whale Dump)"
            whale_warning = "SAFE: Whales trapped breakout buyers above BSL. High-probability short."
        elif ((entry_price - curr_price) / atr) > 1.8:
            whale_warning = "DANGER (CHASE TRAP): Already dumped! Wait for bounce back to Bearish OB."
        else:
            whale_warning = "CLEAN: Short limit at OB zone; move SL to Entry once TP1 hits."

    risk_dist = abs(entry_price - stop_loss)
    reward_dist = abs(tp2 - entry_price)
    rr_ratio = round(reward_dist / risk_dist, 2) if risk_dist > 0 else 2.0
    sl_pct = round((risk_dist / entry_price) * 100, 2) if entry_price > 0 else 1.0

    candles = []
    for idx in range(max(0, len(df) - 35), len(df)):
        candles.append({
            "t": str(df.index[idx])[:16],
            "o": fmt_price(float(open_p[idx])),
            "h": fmt_price(float(high[idx])),
            "l": fmt_price(float(low[idx])),
            "c": fmt_price(float(close[idx]))
        })

    clean_name = symbol.replace(".KA", "").replace("/USDT", "")
    return {
        "symbol": symbol,
        "display": clean_name,
        "market": market,
        "price": fmt_price(curr_price),
        "change_pct": round(pct_change, 2),
        "strength": strength_score,
        "side": ob_type,
        "ob_low": ob_low,
        "ob_high": ob_high,
        "entry": entry_price,
        "sl": stop_loss,
        "sl_pct": sl_pct,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "bsl": bsl,
        "ssl": ssl,
        "vol_ratio": vol_ratio,
        "rr": rr_ratio,
        "trap": trap_status,
        "whale_warning": whale_warning,
        "candles": candles
    }


async def scan_crypto_market():
    exchange = ccxt.binance({"enableRateLimit": True})
    results = []
    try:
        for sym in MARKETS["CRYPTO"]:
            try:
                ohlcv = await exchange.fetch_ohlcv(sym, timeframe="1h", limit=50)
                df = pd.DataFrame(ohlcv, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
                df["Timestamp"] = pd.to_datetime(df["Timestamp"], unit="ms")
                df.set_index("Timestamp", inplace=True)
                item = compute_order_block_metrics(df, sym, "CRYPTO")
                if item:
                    results.append(item)
            except Exception:
                continue
    finally:
        await exchange.close()
    return results


def scan_equity_market(market_key: str):
    symbols = MARKETS[market_key]
    results = []
    try:
        data = yf.download(symbols, period="2mo", interval="1d", group_by="ticker", progress=False, threads=True)
        for sym in symbols:
            try:
                df = data[sym] if len(symbols) > 1 else data
                item = compute_order_block_metrics(df, sym, market_key)
                if item:
                    results.append(item)
            except Exception:
                continue
    except Exception:
        pass
    return results


async def fetch_market_news_and_ai_brief(market: str, top_bulls: list, top_bears: list):
    headlines = []
    for url in NEWS_FEEDS.get(market, []):
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:5]:
                title = entry.get("title", "")
                link = entry.get("link", "#")
                pub = entry.get("published", "")[:22]
                bull_words = ["surge", "rally", "gain", "cut", "etf", "approval", "growth", "profit", "high", "bull", "soar", "investment"]
                bear_words = ["crash", "drop", "inflation", "war", "tax", "ban", "hack", "loss", "fall", "bear", "rate hike", "deficit"]
                t_low = title.lower()
                score = sum(1 for w in bull_words if w in t_low) - sum(1 for w in bear_words if w in t_low)
                tag = "BULLISH" if score > 0 else ("BEARISH" if score < 0 else "NEUTRAL")
                headlines.append({"title": title, "link": link, "time": pub, "sentiment": tag})
        except Exception:
            continue

    api_key = os.getenv("ANTHROPIC_API_KEY")
    bull_names = ", ".join([f"{x['display']} (Entry {x['entry']}, SL {x['sl']})" for x in top_bulls[:2]])
    bear_names = ", ".join([f"{x['display']} (Entry {x['entry']}, SL {x['sl']})" for x in top_bears[:2]])

    ai_summary = (
        f"[WHALE SHIELD & OB SCANNER · {market}] "
        f"High-conviction Bullish setups: {bull_names or 'None (Market Choppy)'}. "
        f"Bearish distribution setups: {bear_names or 'None'}. "
        f"Rule: Never risk >1% per trade; always use Limit Orders inside OB zones and move SL to Entry at TP1."
    )

    if api_key and headlines:
        try:
            client = AsyncAnthropic(api_key=api_key)
            news_text = "\n".join([f"- {h['title']}" for h in headlines[:8]])
            prompt = (
                f"You are an institutional risk & order-block desk analyst protecting a small retail trader from whale stop-hunts. "
                f"Market: {market}. Bullish Setups: {bull_names}. Bearish Setups: {bear_names}.\n"
                f"Headlines:\n{news_text}\n"
                f"In 3 concise sentences (English/Roman Urdu mix), summarize the trend catalyst, warn where whales might trap FOMO traders, "
                f"and highlight the cleanest Entry/SL/TP setup."
            )
            msg = await client.messages.create(
                model="claude-3-5-sonnet-latest",
                max_tokens=230,
                messages=[{"role": "user", "content": prompt}]
            )
            ai_summary = msg.content[0].text
        except Exception:
            pass

    return {"headlines": headlines[:10], "ai_brief": ai_summary}
