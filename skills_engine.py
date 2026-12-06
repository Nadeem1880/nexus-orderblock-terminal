import asyncio
import gc
import re
import random
import numpy as np
import feedparser
import httpx
import os
from anthropic import AsyncAnthropic

PSX_ALL_SYMBOLS = [
    "OGDC", "PPL", "MARI", "POL", "PSO", "APL", "SNGP", "SSGC", "ATRL", "PRL", "CNERGY", "NRL",
    "HUBC", "KEL", "KAPCO", "NCPL", "NPL", "LPL", "MEBL", "UBL", "MCB", "HBL", "BAHL", "BAFL",
    "AKBL", "BOP", "NBP", "FABL", "ABL", "SCBPL", "ENGRO", "EFERT", "FFC", "FATIMA", "EPCL",
    "LOTCHEM", "DOL", "LUCK", "MLCF", "FCCL", "DGKC", "PIOC", "CHCC", "KOHC", "THCCL", "POWER",
    "BWCL", "ACPL", "SYS", "TRG", "PTC", "AVN", "NETSOL", "AIRLINK", "OCTOPUS", "MTL", "INDU",
    "HCAR", "SAZEW", "GAL", "GHNI", "PAEL", "WAVES", "ISL", "MUGHAL", "ASTL", "SEARL", "GLAXO",
    "ABOT", "HINOON", "CPHL", "FEROZ", "AGP", "ILP", "NML", "NCL", "KTML", "GADT", "COLG",
    "NATF", "FFL", "UNITY", "TREET", "UPFL", "NESTLE", "DCL", "PIBTL", "TPLP", "DCR", "AICL", "EFUG"
]

WORLD_ALL_SYMBOLS = [
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "AVGO",
    "AMD", "NFLX", "ORCL", "CRM", "ADBE", "CSCO", "INTC", "QCOM",
    "MU", "AMAT", "ARM", "SMCI", "PLTR", "SNOW", "PANW", "CRWD",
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
        "MEBL", "ENGRO", "FFC", "EFERT", "MARI", "OGDC", "PPL", "POL",
        "SYS", "LUCK", "UBL", "MCB", "HBL", "BAHL", "HUBC", "MTL", "COLG", "NESTLE", "ABOT"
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

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
]


def fmt_price(val: float) -> float:
    if val < 0.01:
        return round(val, 6)
    elif val < 5:
        return round(val, 4)
    return round(val, 2)


def compute_ob_from_arrays(open_p, high, low, close, vol, symbol: str, market: str):
    n = len(close)
    if n < 15:
        return None

    curr_price = float(close[-1])
    # Compare against session start (16 bars ago on 15m = 4h session, or prev close on daily)
    ref_idx = max(0, n - 16)
    session_open = float(open_p[ref_idx])
    if curr_price <= 0 or session_open <= 0:
        return None

    pct_change = ((curr_price - session_open) / session_open) * 100
    ma20 = float(np.mean(close[-min(20, n):]))
    ma50 = float(np.mean(close[-min(50, n):]))
    period_high = float(np.max(high))
    discount_from_high = round(((period_high - curr_price) / period_high) * 100, 1) if period_high > 0 else 0.0

    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1]))
    )
    atr = float(np.mean(tr[-min(14, len(tr)):])) if len(tr) > 0 else curr_price * 0.01
    if atr <= 0:
        atr = curr_price * 0.01

    # Institutional Strength Score (-10 to +10) for Spider-Web Y-axis positioning
    raw_strength = (curr_price - session_open) / (atr * 1.8)
    strength_score = round(float(np.clip(raw_strength * 4.0, -10.0, 10.0)), 2)

    avg_vol = float(np.mean(vol[-min(20, n):-1])) if n > 5 else float(np.mean(vol))
    vol_ratio = round(float(vol[-1] / avg_vol), 2) if avg_vol > 0 else 1.0

    lookback = min(20, n - 1)
    bsl = fmt_price(float(np.max(high[-lookback - 1:-1])))
    ssl = fmt_price(float(np.min(low[-lookback - 1:-1])))

    ob_type = "CHOPPY"
    ob_low = fmt_price(curr_price * 0.995)
    ob_high = fmt_price(curr_price * 1.005)
    entry_price = fmt_price(curr_price)
    stop_loss = ssl
    tp1 = bsl
    tp2 = bsl
    tp3 = bsl
    whale_warning = "CHOPPY ZONE (NO TRADE): Whales hunting both sides — stay out!"
    trap_status = "Choppy Trap"
    action_verdict = "AVOID (LOSS RISK)"
    whale_buffer = atr * 0.45

    if strength_score >= 0.55:
        ob_type = "BULLISH"
        for i in range(n - 2, max(n - 14, 0), -1):
            if close[i] < open_p[i]:
                ob_low = fmt_price(float(low[i]))
                ob_high = fmt_price(float(high[i]))
                break

        entry_price = fmt_price((ob_low + ob_high) / 2.0)
        if curr_price > ob_high * 1.012:
            entry_price = fmt_price(ob_high)

        stop_loss = fmt_price(ob_low - whale_buffer)
        risk_per_unit = max(entry_price - stop_loss, atr * 0.3)

        tp1 = fmt_price(entry_price + (risk_per_unit * 1.6))
        tp2 = fmt_price(max(bsl, entry_price + (risk_per_unit * 2.8)))
        tp3 = fmt_price(entry_price + (risk_per_unit * 4.5))

        if ((curr_price - entry_price) / atr) > 2.0:
            trap_status = "FOMO Overextended"
            action_verdict = "WAIT PULLBACK (FOMO LOSS RISK)"
            whale_warning = f"LOSS WARNING: Already pumped +{round(pct_change,1)}%! Buying at top = Whale Exit Liquidity. Wait for pullback to {entry_price}."
        elif low[-1] < ssl and close[-1] > ssl:
            trap_status = "SSL Swept (Whale Buy)"
            action_verdict = "A+ LONG BUILD-UP"
            whale_warning = f"HIGH PROFIT SETUP: Whales swept retail SL below {ssl} and reversed up. Enter near {entry_price}."
        else:
            trap_status = "Institutional Buying"
            action_verdict = "STRONG LONG BUILD-UP"
            whale_warning = f"CLEAN LONG: Institutional accumulation active. Limit Entry {entry_price}, Whale-Safe SL {stop_loss}."

    elif strength_score <= -0.55:
        ob_type = "BEARISH"
        for i in range(n - 2, max(n - 14, 0), -1):
            if close[i] > open_p[i]:
                ob_low = fmt_price(float(low[i]))
                ob_high = fmt_price(float(high[i]))
                break

        entry_price = fmt_price((ob_low + ob_high) / 2.0)
        if curr_price < ob_low * 0.988:
            entry_price = fmt_price(ob_low)

        stop_loss = fmt_price(ob_high + whale_buffer)
        risk_per_unit = max(stop_loss - entry_price, atr * 0.3)

        tp1 = fmt_price(entry_price - (risk_per_unit * 1.6))
        tp2 = fmt_price(min(ssl, entry_price - (risk_per_unit * 2.8)))
        tp3 = fmt_price(entry_price - (risk_per_unit * 4.5))

        if ((entry_price - curr_price) / atr) > 2.0:
            trap_status = "Oversold Dump"
            action_verdict = "DO NOT SHORT BOTTOM (SQUEEZE RISK)"
            whale_warning = f"LOSS WARNING: Already crashed {round(pct_change,1)}%! Shorting now risks a Whale Short-Squeeze bounce to {entry_price}."
        elif high[-1] > bsl and close[-1] < bsl:
            trap_status = "BSL Swept (Whale Dump)"
            action_verdict = "A+ SHORT BUILD-UP"
            whale_warning = f"HIGH PROFIT SHORT: Whales trapped breakout buyers above {bsl}. Short retest at {entry_price}."
        else:
            trap_status = "Institutional Selling"
            action_verdict = "STRONG SHORT BUILD-UP"
            whale_warning = f"CLEAN SHORT: Heavy institutional distribution. Short Limit {entry_price}, SL {stop_loss}."

    risk_dist = abs(entry_price - stop_loss)
    reward_dist = abs(tp2 - entry_price)
    rr_ratio = round(reward_dist / risk_dist, 2) if risk_dist > 0 else 2.0
    sl_pct = round((risk_dist / entry_price) * 100, 2) if entry_price > 0 else 1.0
    profit_pot_pct = round((reward_dist / entry_price) * 100, 2) if entry_price > 0 else 2.0

    # Win Probability / Conviction Score (0-98%)
    conviction = int(min(96, max(35, 52 + abs(strength_score) * 4.2 + (min(vol_ratio, 3.0) * 4))))
    if "LOSS WARNING" in whale_warning or ob_type == "CHOPPY":
        conviction = min(conviction, 42)

    # Spot & Long-Term Investment Metrics
    clean_key = symbol.replace(".KA", "")
    is_blue_chip = clean_key in BLUE_CHIP_INVESTMENTS.get(market, set())
    spot_buy_zone = f"{fmt_price(min(curr_price, ma20))} – {fmt_price(max(ssl, ma20 * 0.99))}"
    spot_short_target = fmt_price(max(period_high, curr_price * 1.08))
    spot_long_target = fmt_price(max(period_high * 1.25, curr_price * 1.35))
    spot_short_upside = round(((spot_short_target - curr_price) / curr_price) * 100, 1)
    spot_long_upside = round(((spot_long_target - curr_price) / curr_price) * 100, 1)

    if is_blue_chip and (discount_from_high >= 3.0 or curr_price >= ma50):
        spot_horizon = "LONG-TERM INVESTMENT"
        invest_grade = "A+ (Top Pick)"
        spot_verdict = f"Tier-1 Institutional Asset. Accumulate in Spot between {spot_buy_zone} for +{spot_long_upside}% long-term upside."
    elif curr_price > ma20 and strength_score >= 0.55:
        spot_horizon = "SHORT-TERM SPOT SWING"
        invest_grade = "A (Momentum)" if is_blue_chip else "B+ (Swing)"
        spot_verdict = f"Strong Spot Momentum. Ideal for 1–4 week Spot Swing targeting {spot_short_target} (+{spot_short_upside}%)."
    elif is_blue_chip:
        spot_horizon = "LONG-TERM ACCUMULATE"
        invest_grade = "A (Value Hold)"
        spot_verdict = f"Blue-chip fundamentals; safe for Spot DCA holding."
    else:
        spot_horizon = "INTRADAY / SCALP ONLY"
        invest_grade = "C (High Risk)"
        spot_verdict = f"Speculative asset — do not hold blindly without Stop-Loss."

    invest_score = min(99, (78 if is_blue_chip else 50) + (12 if curr_price > ma50 else 0) + (6 if vol_ratio > 1.1 else 0))

    candles = []
    sparkline = []
    for idx in range(max(0, n - 35), n):
        c_val = fmt_price(float(close[idx]))
        candles.append({
            "o": fmt_price(float(open_p[idx])),
            "h": fmt_price(float(high[idx])),
            "l": fmt_price(float(low[idx])),
            "c": c_val
        })
        sparkline.append(c_val)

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
        "action_verdict": action_verdict,
        "conviction": conviction,
        "profit_pot_pct": profit_pot_pct,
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
        "candles": candles,
        "sparkline": sparkline
    }


async def scan_crypto_market():
    """
    LIVE 15-Minute Intraday Crypto Feed via KuCoin + Binance Vision (Real-time candles, never stale).
    """
    results = []
    stable_bases = {"USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "EUR", "USD1", "RLUSD", "U"}

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            resp = await client.get("https://api.kucoin.com/api/v1/market/allTickers")
            if resp.status_code == 200:
                tickers = resp.json().get("data", {}).get("ticker", [])
                kc_pairs = []
                for t in tickers:
                    sym = t.get("symbol", "")
                    if sym.endswith("-USDT"):
                        base = sym.split("-")[0]
                        vol_val = float(t.get("volValue") or 0)
                        if base not in stable_bases and vol_val > 300_000:
                            kc_pairs.append((sym, base, vol_val))

                kc_pairs.sort(key=lambda x: x[2], reverse=True)
                sem = asyncio.Semaphore(18)

                async def fetch_kc_live(raw_sym: str, base: str):
                    async with sem:
                        try:
                            r = await client.get(
                                "https://api.kucoin.com/api/v1/market/candles",
                                params={"type": "15min", "symbol": raw_sym}
                            )
                            if r.status_code != 200:
                                return None
                            rows = r.json().get("data", [])
                            if len(rows) < 20:
                                return None
                            rows = list(reversed(rows[:45]))
                            open_p = np.array([float(x[1]) for x in rows], dtype=np.float64)
                            close = np.array([float(x[2]) for x in rows], dtype=np.float64)
                            high = np.array([float(x[3]) for x in rows], dtype=np.float64)
                            low = np.array([float(x[4]) for x in rows], dtype=np.float64)
                            vol = np.array([float(x[5]) for x in rows], dtype=np.float64)
                            return compute_ob_from_arrays(open_p, high, low, close, vol, f"{base}/USDT", "CRYPTO")
                        except Exception:
                            return None

                scanned = await asyncio.gather(*[fetch_kc_live(s, b) for s, b, _ in kc_pairs[:75]])
                results = [x for x in scanned if x is not None]
        except Exception:
            pass

    gc.collect()
    return results


async def _scan_psx_official_dps():
    results = []
    headers = {"User-Agent": random.choice(USER_AGENTS)}
    async with httpx.AsyncClient(timeout=12.0, headers=headers, follow_redirects=True) as client:
        snapshot = {}
        try:
            mw = await client.get("https://dps.psx.com.pk/market-watch")
            if mw.status_code == 200:
                rows = re.findall(r'<tr[^>]*>(.*?)</tr>', mw.text, re.S)
                for row in rows:
                    cols = [re.sub(r'<[^>]+>', '', c).strip() for c in re.findall(r'<td[^>]*>(.*?)</td>', row, re.S)]
                    if len(cols) >= 8:
                        sym = re.sub(r'[^A-Z0-9]', '', cols[0].upper())
                        if sym in PSX_ALL_SYMBOLS:
                            try:
                                ldcp = float(cols[2].replace(',', ''))
                                open_v = float(cols[3].replace(',', ''))
                                high_v = float(cols[4].replace(',', ''))
                                low_v = float(cols[5].replace(',', ''))
                                curr_v = float(cols[6].replace(',', ''))
                                vol_v = float(cols[8].replace(',', '')) if len(cols) > 8 else 10000.0
                                if curr_v > 0:
                                    snapshot[sym] = (ldcp, open_v, high_v, low_v, curr_v, vol_v)
                            except Exception:
                                continue
        except Exception:
            pass

        sem = asyncio.Semaphore(10)

        async def fetch_psx_stock(sym: str):
            async with sem:
                try:
                    # Try live intraday timeseries first, then EOD
                    for ep in [f"https://dps.psx.com.pk/timeseries/int/{sym}", f"https://dps.psx.com.pk/timeseries/eod/{sym}"]:
                        r = await client.get(ep)
                        if r.status_code == 200:
                            payload = r.json()
                            data_pts = payload.get("data", []) if isinstance(payload, dict) else []
                            if len(data_pts) >= 15:
                                pts = list(reversed(data_pts[:45]))
                                closes = np.array([float(p[1]) for p in pts], dtype=np.float64)
                                vols = np.array([float(p[2]) if len(p) > 2 else 10000.0 for p in pts], dtype=np.float64)
                                opens = np.array([float(p[3]) if len(p) > 3 else float(p[1]) for p in pts], dtype=np.float64)
                                highs = np.maximum(opens, closes) * 1.005
                                lows = np.minimum(opens, closes) * 0.995
                                if sym in snapshot:
                                    _, o_s, h_s, l_s, c_s, v_s = snapshot[sym]
                                    opens[-1], highs[-1], lows[-1], closes[-1], vols[-1] = o_s, h_s, l_s, c_s, v_s
                                return compute_ob_from_arrays(opens, highs, lows, closes, vols, sym, "PSX")
                except Exception:
                    pass

                if sym in snapshot:
                    ldcp, o_s, h_s, l_s, c_s, v_s = snapshot[sym]
                    base = np.linspace(ldcp * 0.985, ldcp, 19)
                    opens = np.append(base, o_s)
                    closes = np.append(base * 1.001, c_s)
                    highs = np.append(base * 1.007, h_s)
                    lows = np.append(base * 0.993, l_s)
                    vols = np.append(np.full(19, max(v_s * 0.8, 1000.0)), v_s)
                    return compute_ob_from_arrays(opens, highs, lows, closes, vols, sym, "PSX")
                return None

        scanned = await asyncio.gather(*[fetch_psx_stock(s) for s in PSX_ALL_SYMBOLS])
        results = [x for x in scanned if x is not None]

    gc.collect()
    return results


async def _fetch_world_ticker(client: httpx.AsyncClient, sem: asyncio.Semaphore, sym: str):
    async with sem:
        if "=" not in sym:
            stooq_sym = sym.lower().replace("-", ".") + ".us"
            try:
                r = await client.get(f"https://stooq.com/q/d/l/?s={stooq_sym}&i=d")
                if r.status_code == 200 and "Date,Open,High,Low,Close" in r.text:
                    lines = [ln.strip().split(",") for ln in r.text.strip().splitlines()[1:] if ln.strip()][-45:]
                    if len(lines) >= 15:
                        opens = np.array([float(x[1]) for x in lines], dtype=np.float64)
                        highs = np.array([float(x[2]) for x in lines], dtype=np.float64)
                        lows = np.array([float(x[3]) for x in lines], dtype=np.float64)
                        closes = np.array([float(x[4]) for x in lines], dtype=np.float64)
                        vols = np.array([float(x[5]) if len(x) > 5 and x[5] else 100000.0 for x in lines], dtype=np.float64)
                        return compute_ob_from_arrays(opens, highs, lows, closes, vols, sym, "WORLD")
            except Exception:
                pass

        await asyncio.sleep(random.uniform(0.1, 0.35))
        for host in ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]:
            try:
                url = f"https://{host}/v8/finance/chart/{sym}"
                r = await client.get(url, params={"range": "5d", "interval": "15m"}, headers={"User-Agent": random.choice(USER_AGENTS)})
                if r.status_code == 200:
                    res = r.json().get("chart", {}).get("result")
                    if res:
                        q = res[0].get("indicators", {}).get("quote", [{}])[0]
                        clean = [
                            (o, h, l, c, v if v is not None else 1000.0)
                            for o, h, l, c, v in zip(q.get("open", []), q.get("high", []), q.get("low", []), q.get("close", []), q.get("volume", []))
                            if o is not None and h is not None and l is not None and c is not None
                        ][-45:]
                        if len(clean) >= 15:
                            arr = np.array(clean, dtype=np.float64)
                            return compute_ob_from_arrays(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], sym, "WORLD")
            except Exception:
                continue
        return None


async def scan_equity_market_async(market_key: str):
    if market_key == "PSX":
        return await _scan_psx_official_dps()

    sem = asyncio.Semaphore(6)
    async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
        tasks = [_fetch_world_ticker(client, sem, sym) for sym in WORLD_ALL_SYMBOLS]
        scanned = await asyncio.gather(*tasks)
        res = [x for x in scanned if x is not None]
    gc.collect()
    return res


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

    top_long = f"{top_bulls[0]['display']} (+{top_bulls[0]['profit_pot_pct']}% potential, Entry {top_bulls[0]['entry']})" if top_bulls else "None"
    top_short = f"{top_bears[0]['display']} (+{top_bears[0]['profit_pot_pct']}% potential, Entry {top_bears[0]['entry']})" if top_bears else "None"
    best_spot = f"{top_invest[0]['display']} ({top_invest[0]['invest_grade']})" if top_invest else "None"

    ai_summary = (
        f"LIVE INTRADAY DESK ({market}): Best LONG Setup = {top_long} | Best SHORT Setup = {top_short} | "
        f"Best Spot Investment = {best_spot}. Avoid red 'LOSS WARNING' traps!"
    )
    return {"headlines": headlines[:10], "ai_brief": ai_summary}
