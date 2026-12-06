import os
import time
import asyncio
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from skills_engine import scan_crypto_market, scan_equity_market, fetch_market_news_and_ai_brief

app = FastAPI(title="Nexus OrderBlock Terminal")
app.add_middleware(SessionMiddleware, secret_key=os.getenv("SECRET_KEY", "nexus-ob-super-secret-2026"))
templates = Jinja2Templates(directory="templates")

CACHE = {}
CACHE_TTL = 60  # 1-minute live refresh cycle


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
        return JSONResponse(CACHE[market]["data"])

    if market == "CRYPTO":
        items = await scan_crypto_market()
    else:
        loop = asyncio.get_event_loop()
        items = await loop.run_in_executor(None, scan_equity_market, market)

    bullish = sorted([x for x in items if x["side"] == "BULLISH"], key=lambda x: x["strength"], reverse=True)
    bearish = sorted([x for x in items if x["side"] == "BEARISH"], key=lambda x: x["strength"])
    choppy_count = len([x for x in items if x["side"] == "CHOPPY"])

    news_data = await fetch_market_news_and_ai_brief(market, bullish, bearish)

    payload = {
        "market": market,
        "updated_at": time.strftime("%H:%M:%S UTC", time.gmtime()),
        "breadth": {
            "bullish": len(bullish),
            "bearish": len(bearish),
            "choppy": choppy_count,
            "total": len(items)
        },
        "bullish": bullish,
        "bearish": bearish,
        "all_dots": items,
        "news": news_data["headlines"],
        "ai_brief": news_data["ai_brief"]
    }

    CACHE[market] = {"ts": now, "data": payload}
    return JSONResponse(payload)
