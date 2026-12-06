import asyncio
import ccxt.async_support as ccxt
import yfinance as yf
import pandas as pd
import numpy as np
import feedparser
import httpx
import os
from anthropic import AsyncAnthropic

# Verified Active PSX KSE-100 & Mainboard Tickers on Yahoo Finance (.KA)
PSX_ALL_SYMBOLS = [
    "OGDC.KA", "PPL.KA", "MARI.KA", "POL.KA", "PSO.KA", "APL.KA",
    "SNGP.KA", "SSGC.KA", "ATRL.KA", "PRL.KA", "CNERGY.KA", "NRL.KA",
    "HUBC.KA", "KEL.KA", "KAPCO.KA", "NCPL.KA", "NPL.KA", "LPL.KA",
    "MEBL.KA", "UBL.KA", "MCB.KA", "HBL.KA", "BAHL.KA", "BAFL.KA",
    "AKBL.KA", "BOP.KA", "NBP.KA", "FABL.KA", "ABL.KA", "SCBPL.KA",
    "ENGRO.KA", "EFERT.KA", "FFC.KA", "FATIMA.KA", "EPCL.KA", "LOTCHEM.KA", "DOL.KA",
    "LUCK.KA", "MLCF.KA", "FCCL.KA", "DGKC.KA", "PIOC.KA", "CHCC.KA",
    "KOHC.KA", "THCCL.KA", "POWER.KA", "BWCL.KA", "ACPL.KA",
    "SYS.KA", "TRG.KA", "PTC.KA", "AVN.KA", "NETSOL.KA", "AIRLINK.KA", "OCTOPUS.KA",
    "MTL.KA", "INDU.KA", "HCAR.KA", "SAZEW.KA", "GAL.KA", "GHNI.KA",
    "PAEL.KA", "WAVES.KA", "ISL.KA", "MUGHAL.KA", "ASTL.KA",
    "SEARL.KA", "GLAXO.KA", "ABOT.KA", "HINOON.KA", "CPHL.KA", "FEROZ.KA", "AGP.KA",
    "ILP.KA", "NML.KA", "NCL.KA", "KTML.KA", "GADT.KA", "COLG.KA",
    "NATF.KA", "FFL.KA", "UNITY.KA", "TREET.KA", "UPFL.KA", "NESTLE.KA",
    "DCL.KA", "PIBTL.KA", "TPLP.KA", "DCR.KA", "AICL.KA", "EFUG.KA", "PAKT.KA"
]

WORLD_ALL_SYMBOLS = [
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "AVGO",
    "AMD", "NFLX", "ORCL", "CRM", "ADBE", "CSCO", "INTC", "QCOM",
    "MU", "AMAT", "LRCX", "ARM", "SMCI", "PLTR", "SNOW", "PANW", "CRWD",
    "COIN", "MSTR", "HOOD", "PYPL", "SOFI", "MARA", "RIOT",
    "WMT", "COST", "HD", "MCD", "SBUX", "NKE", "KO", "PEP", "DIS",
    "UBER", "ABNB", "SHOP", "RIVN", "LCID", "F", "GM",
    "JPM", "BAC", "GS", "MS", "V", "MA", "BRK-B", "LLY", "UNH",
    "JNJ", "PFE", "MRK", "ABBV", "XOM", "CVX", "BA", "CAT", "GE", "RKLB",
    "TSM", "ASML", "BABA", "PDD", "JD", "NIO", "SONY", "SAP",
    "GC=F", "SI=F", "CL=F", "NQ=F", "ES=F", "EURUSD=X", "GBPUSD=X", "USDJPY=X"
]

BLUE_CHIP_INVESTMENTS = {
    "CRYPTO": {
        "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
        "LINK/USDT", "AVAX/USDT", "ADA/USDT", "SUI/USDT", "TON/USDT", "NEAR/USDT"
    },
    "PSX": {
        "MEBL.KA", "ENGRO.KA", "FFC.KA", "EFERT.KA", "MARI.KA", "OGDC.KA",
        "PPL.KA", "POL.KA", "SYS.KA", "LUCK.KA", "UBL.KA", "MCB.KA",
        "HBL.KA", "BAHL.KA", "HUBC.KA", "MTL.KA", "COLG.KA", "NESTLE.KA", "ABOT.KA"
    },
    "WORLD": {
        "NVDA", "MSFT", "AAPL", "GOOGL", "AMZN", "META", "AVGO",
        "BRK-B", "JPM", "V", "MA", "LLY", "COST", "WMT", "TSM", "ASML", "GC=F"
    }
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
    if df is None or len(df) < 25:
        return None

    df = df.dropna().copy()
    if len(df) < 25:
        return None

    close = df['Close'].values
    open_p = df['Open'].values
    high = df['High'].values
    low = df['Low'].values
    vol = df['Volume'].values if 'Volume' in df else np.ones(len(df))

    curr_price = float(close[-1])
    prev_close = float(close[-2])
    if curr_price <= 0 or prev_close <= 0:
        return None

    pct_change = ((curr_price - prev_close) / prev_close) * 100

    ma20 = float(np.mean(close[-20:]))
    ma50 = float(np.mean(close[-50:])) if len(close) >= 50 else float(np.mean(close))
    period_high = float(np.max(high))
    discount_from_high = round(((period_high - curr_price) / period_high) * 100, 1) if period_high > 0 else 0.0

    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1]))
    )
    atr = float(np.mean(tr[-14:])) if len(tr) >= 14 else float(np.mean(tr))
    if atr == 0:
        atr = curr_price * 0.01

    raw_strength = (curr_price - prev_close) / atr
    strength_score = round(float(np.clip(raw_strength * 3.5, -10.0, 10.0)), 2)

    avg_vol = float(np.mean(vol[-20:-1])) if len(vol) > 20 else float(np.mean(vol))
    vol_ratio = round(float(vol[-1] / avg_vol), 2) if avg_vol > 0 else 1.0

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

    is_blue_chip = symbol in BLUE_CHIP_INVESTMENTS.get(market, set())
    spot_buy_zone = f"{fmt_price(min(curr_price, ma20))} – {fmt_price(max(ssl, ma20 * 0.98))}"
    spot_short_target = fmt_price(max(period_high, curr_price * 1.12))
    spot_long_target = fmt_price(max(period_high * 1.25, curr_price * 1.35))
    spot_short_upside = round(((spot_short_target - curr_price) / curr_price) * 100, 1)
    spot_long_upside = round(((spot_long_target - curr_price) / curr_price) * 100, 1)

    if is_blue_chip and (discount_from_high >= 6.0 or curr_price >= ma50):
        spot_horizon = "LONG-TERM & INVESTMENT"
        invest_grade = "A+ (Top Pick)"
        spot_verdict = (
            f"Tier-1 Institutional Asset ({discount_from_high}% below recent peak). "
            f"Ideal for Spot DCA accumulation between {spot_buy_zone} for {spot_long_upside}% long-term upside."
        )
    elif curr_price > ma20 and strength_score >= 0.45:
        spot_horizon = "SHORT-TERM SPOT SWING"
        invest_grade = "A (Momentum)" if is_blue_chip else "B+ (Swing)"
        spot_verdict = (
            f"Strong Spot Momentum above 20-MA ({fmt_price(ma20)}). "
            f"Good for 1–4 week Spot Swing targeting {spot_short_target} (+{spot_short_upside}%)."
        )
    elif is_blue_chip:
        spot_horizon = "LONG-TERM ACCUMULATE"
        invest_grade = "A (Value Hold)"
        spot_verdict = (
            f"Blue-chip fundamentals; currently consolidating. Accumulate slowly in Spot for 12+ month hold."
        )
    else:
        spot_horizon = "SHORT-TERM ONLY"
        invest_grade = "C (Speculative)"
        spot_verdict = (
            f"High-beta speculative asset. Only trade short-term Spot bounces with strict stop-loss; avoid blind long-term hold."
        )

    invest_score = 50
    if is_blue_chip:
        invest_score += 28
    if curr_price > ma50:
        invest_score += 10
    if 5.0 <= discount_from_high <= 25.0:
        invest_score += 12
    if vol_ratio >= 1.1:
        invest_score += 5
    invest_score = min(invest_score, 99)

    candles = []
    for idx in range(max(0, len(df) - 35), len(df)):
        candles.append({
            "t": str(df.index[idx])[:16],
            "o": fmt_price(float(open_p[idx])),
            "h": fmt_price(float(high[idx])),
            "l": fmt_price(float(low[idx])),
            "c": fmt_price(float(close[idx]))
        })

    clean_name = (
        symbol.replace(".KA", "")
        .replace("/USDT", "")
        .replace("=F", "")
        .replace("=X", "")
    )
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
        "is_blue_chip": is_blue_chip,
        "spot_horizon": spot_horizon,
        "invest_grade": invest_grade,
        "invest_score": invest_score,
        "discount_pct": discount_from_high,
        "spot_buy_zone": spot_buy_zone,
        "spot_short_target": spot_short_target,
        "spot_short_upside": spot_short_upside,
        "spot_long_target": spot_long_target,
        "spot_long_upside": spot_long_upside,
        "spot_verdict": spot_verdict,
        "candles": candles
    }


async def scan_crypto_market():
    """
    Uses Binance Public Data Vision API (data-api.binance.vision) which works globally
    including US cloud servers (Render) without HTTP 451 geo-restrictions, with Bybit fallback.
    """
    results = []
    stable_bases = {"USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "EUR", "USD1", "RLUSD", "U"}

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get("https://data-api.binance.vision/api/v3/ticker/24hr")
            if resp.status_code == 200:
                tickers = resp.json()
                usdt_pairs = []
                for t in tickers:
                    sym = t.get("symbol", "")
                    if sym.endswith("USDT"):
                        base = sym[:-4]
                        qvol = float(t.get("quoteVolume", 0))
                        if base not in stable_bases and qvol > 1_000_000:
                            usdt_pairs.append((sym, base, qvol))

                usdt_pairs.sort(key=lambda x: x[2], reverse=True)
                top_pairs = usdt_pairs[:110]

                sem = asyncio.Semaphore(20)

                async def fetch_kline(raw_sym: str, base: str):
                    async with sem:
                        try:
                            r = await client.get(
                                "https://data-api.binance.vision/api/v3/klines",
                                params={"symbol": raw_sym, "interval": "1d", "limit": 75}
                            )
                            if r.status_code != 200:
                                return None
                            rows = r.json()
                            df = pd.DataFrame(rows, columns=[
                                "Timestamp", "Open", "High", "Low", "Close", "Volume",
                                "CloseTime", "QuoteVol", "Trades", "TakerBase", "TakerQuote", "Ignore"
                            ])
                            for col in ["Open", "High", "Low", "Close", "Volume"]:
                                df[col] = df[col].astype(float)
                            df["Timestamp"] = pd.to_datetime(df["Timestamp"], unit="ms")
                            df.set_index("Timestamp", inplace=True)
                            return compute_order_block_metrics(df, f"{base}/USDT", "CRYPTO")
                        except Exception:
                            return None

                scanned = await asyncio.gather(*[fetch_kline(s, b) for s, b, _ in top_pairs])
                results = [x for x in scanned if x is not None]
                if results:
                    return results
    except Exception:
        pass

    # Fallback to KuCoin/OKX via CCXT if Binance Vision ever hiccups
    exchange = ccxt.kucoin({"enableRateLimit": True})
    try:
        tickers = await exchange.fetch_tickers()
        pairs = [
            (s, float(t.get("quoteVolume") or 0))
            for s, t in tickers.items()
            if s.endswith("/USDT") and s.split("/")[0] not in stable_bases
        ]
        pairs.sort(key=lambda x: x[1], reverse=True)
        sem = asyncio.Semaphore(12)

        async def fetch_ccxt(sym: str):
            async with sem:
                try:
                    ohlcv = await exchange.fetch_ohlcv(sym, timeframe="1d", limit=75)
                    df = pd.DataFrame(ohlcv, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
                    df["Timestamp"] = pd.to_datetime(df["Timestamp"], unit="ms")
                    df.set_index("Timestamp", inplace=True)
                    return compute_order_block_metrics(df, sym, "CRYPTO")
                except Exception:
                    return None

        scanned = await asyncio.gather(*[fetch_ccxt(s) for s, _ in pairs[:90]])
        results = [x for x in scanned if x is not None]
    finally:
        await exchange.close()
    return results


def scan_equity_market(market_key: str):
    """
    Downloads PSX or World tickers in safe chunks of 25 to avoid Yahoo Finance rate limits.
    """
    symbols = PSX_ALL_SYMBOLS if market_key == "PSX" else WORLD_ALL_SYMBOLS
    results = []
    chunk_size = 25

    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i:i + chunk_size]
        try:
            data = yf.download(chunk, period="6mo", interval="1d", group_by="ticker", progress=False, threads=False)
            for sym in chunk:
                try:
                    df = data[sym] if len(chunk) > 1 else data
                    item = compute_order_block_metrics(df, sym, market_key)
                    if item:
                        results.append(item)
                except Exception:
                    continue
        except Exception:
            continue
    return results


async def fetch_market_news_and_ai_brief(market: str, top_bulls: list, top_bears: list, top_invest: list):
    headlines = []
    for url in NEWS_FEEDS.get(market, []):
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:6]:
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
    if api_key and api_key.lower() in {"none", "skip", ""}:
        api_key = None

    bull_names = ", ".join([f"{x['display']} (Entry {x['entry']})" for x in top_bulls[:3]])
    invest_names = ", ".join([f"{x['display']} ({x['invest_grade']})" for x in top_invest[:4]])

    ai_summary = (
        f"[FULL MARKET SCAN · {market}] "
        f"Top Futures Momentum: {bull_names or 'Choppy (Stay in Spot)'}. "
        f"Best Spot & Long-Term Investments: {invest_names}. "
        f"Rule: Trade Futures with max 1% risk & Whale-Safe SL, while compounding 70% capital in A+ Spot assets."
    )

    if api_key and headlines:
        try:
            client = AsyncAnthropic(api_key=api_key)
            news_text = "\n".join([f"- {h['title']}" for h in headlines[:8]])
            prompt = (
                f"You are a senior portfolio & order-block analyst advising a retail trader on both Futures and Spot Investing. "
                f"Market: {market}. Top Futures Bullish OB: {bull_names}. Best Spot Investments: {invest_names}.\n"
                f"Headlines:\n{news_text}\n"
                f"In 3 concise sentences (English/Roman Urdu mix), explain the market trend, which coin/stock is best for short-term Spot swing, "
                f"and which A+ asset is best for safe long-term investment."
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
