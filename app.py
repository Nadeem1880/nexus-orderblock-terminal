import os
import time
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Form, Body
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from skills_engine import scan_crypto_market, scan_equity_market_async, fetch_market_news_and_ai_brief
from trading_agent import AGENT

CACHE = {}
CACHE_TTL = 15


async def build_market_payload(market: str):
    if market == "CRYPTO":
        items = await scan_crypto_market()
        # Feed live crypto market tick directly into Autonomous AI Agent
        if items:
            await AGENT.process_market_tick(items)
    else:
        items = await scan_equity_market_async(market)

    bullish = sorted(
        [x for x in items if x["side"] == "BULLISH"],
        key=lambda x: (x["conviction"], x["strength"]),
        reverse=True
    )
    bearish = sorted(
        [x for x in items if x["side"] == "BEARISH"],
        key=lambda x: (x["conviction"], abs(x["strength"])),
        reverse=True
    )
    choppy_list = [x for x in items if x["side"] == "CHOPPY"]

    best_investments = sorted(items, key=lambda x: x["invest_score"], reverse=True)
    loss_traps = [x for x in items if "LOSS WARNING" in x["whale_warning"] or x["side"] == "CHOPPY"]

    news_data = await fetch_market_news_and_ai_brief(market, bullish, bearish, best_investments)

    payload = {
        "market": market,
        "updated_at": time.strftime("%H:%M:%S UTC", time.gmtime()),
        "breadth": {
            "bullish": len(bullish),
            "bearish": len(bearish),
            "choppy": len(choppy_list),
            "total": len(items)
        },
        "top_long": bullish[0] if bullish else None,
        "top_short": bearish[0] if bearish else None,
        "top_spot": best_investments[0] if best_investments else None,
        "top_trap": loss_traps[0] if loss_traps else None,
        "bullish": bullish,
        "bearish": bearish,
        "best_investments": best_investments,
        "all_dots": items,
        "news": news_data["headlines"],
        "ai_brief": news_data["ai_brief"],
        "agent": AGENT.status()
    }
    if items:
        CACHE[market] = {"ts": time.time(), "data": payload}
    return payload


async def background_agent_loop():
    while True:
        try:
            await build_market_payload("CRYPTO")
        except Exception:
            pass
        await asyncio.sleep(15)


@asynccontextmanager
async def lifespan(app: FastAPI):
    asyncio.create_task(background_agent_loop())
    asyncio.create_task(build_market_payload("PSX"))
    asyncio.create_task(build_market_payload("WORLD"))
    yield


app = FastAPI(title="Nexus OrderBlock Autonomous Terminal", lifespan=lifespan)
app.add_middleware(SessionMiddleware, secret_key=os.getenv("SECRET_KEY", "nexus-ob-super-secret-2026"))
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    if request.session.get("authenticated"):
        return RedirectResponse(url="/app")
    return RedirectResponse(url="/login?next=%2Fapp")


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, next: str = "/app"):
    return templates.TemplateResponse("login.html", {"request": request, "next": next, "error": None})


@app.post("/login")
async def login_submit(request: Request, code: str = Form(""), guest: str = Form(""), next: str = Form("/app")):
    expected = os.getenv("TERMINAL_ACCESS_CODE", "7860")
    if guest == "1" or code.strip() == expected:
        request.session["authenticated"] = True
        request.session["user_mode"] = "Guest Preview" if guest == "1" else "Pro Desk"
        return RedirectResponse(url=next or "/app", status_code=303)
    return templates.TemplateResponse("login.html", {"request": request, "next": next, "error": "Invalid Access Code. Use Guest Preview or Code 7860."})


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login?next=%2Fapp")


@app.get("/app", response_class=HTMLResponse)
async def terminal_app(request: Request):
    if not request.session.get("authenticated"):
        return RedirectResponse(url="/login?next=%2Fapp")
    return templates.TemplateResponse("app.html", {
        "request": request,
        "user_mode": request.session.get("user_mode", "Pro Desk")
    })


@app.get("/api/scan/{market}")
async def get_market_board(market: str):
    market = market.upper()
    if market not in ["CRYPTO", "PSX", "WORLD"]:
        return JSONResponse({"error": "Invalid market"}, status_code=400)

    now = time.time()
    if market in CACHE and (now - CACHE[market]["ts"] < CACHE_TTL):
        data = CACHE[market]["data"]
        data["agent"] = AGENT.status()
        return JSONResponse(data)

    payload = await build_market_payload(market)
    return JSONResponse(payload)


@app.post("/api/agent/config")
async def update_agent_config(payload: dict = Body(...)):
    AGENT.configure(payload)
    return JSONResponse({"ok": True, "agent": AGENT.status()})


@app.post("/api/agent/toggle")
async def toggle_agent(payload: dict = Body(...)):
    action = payload.get("action", "start")
    if action == "start":
        ok, msg = AGENT.start()
    elif action == "close_all":
        await AGENT.close_all_now()
        ok, msg = True, "All positions closed."
    else:
        ok, msg = AGENT.stop()
    return JSONResponse({"ok": ok, "message": msg, "agent": AGENT.status()})
