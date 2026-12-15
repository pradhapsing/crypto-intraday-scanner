import os
import time
import requests
import pandas as pd
from datetime import datetime, timezone, timedelta
from google import genai

gemini_key = os.environ.get("GEMINI_API_KEY")

# Replace or expand this list with all 97 of your USDT pairs
PAIRS_97 = [
    "ADA/USDT", "APE/USDT", "APR/USDT", "APT/USDT", "ARB/USDT", "ARPA/USDT", "AVAX/USDT", "AXS /USDT", "BAND/USDT", "BLESS  /USDT", "BNB /USDT", "BNT/USDT", "BTC /USDT", "BTW/USDT", "CAKE/USDT", "CHZ/USDT", "CKB/USDT", "CRV/USDT", "DOGE/USDT", "DOT/USDT", "DRAM/USDT", "DYDX/USDT", "EGLD/USDT", "ETC/USDT", "ETH/USDT", "FARTCOIN/USDT", "FIL/USDT", "GOOGL/USDT", "HBAR/USDT", "HYPE/USDT", "ILV/USDT", "IMX/USDT", "INJ/USDT", "JASMY/USDT", "JUP/USDT", "KAS/USDT", "LPT/USDT", "LTC/USDT", "NMR/USDT", "NVDA/USDT", "OGN/USDT", "ONT/USDT", "OP/USDT", "O/USDT", "PENGU/USDT", "PIXEL/USDT", "POL/USDT", "PONS/USDT", "QNT/USDT", "RENDER/USDT", "RUNE/USDT", "SEI/USDT", "SKHYNIX/USDT", "SNX/USDT", "SOL/USDT", "STRK/USDT", "TIA /USDT", "TRIA/USDT", "TRX/USDT", "UAI/USDT", "UMA/USDT", "WIF/USDT", "W/USDT", "XAG/USDT", "XAU/USDT", "XRP/USDT", "XTZ/USDT", "XVS/USDT", "ZK/USDT", "UNITREE/USDT", "SQQQ/USDT", "SUI /USDT", "KOMA/USDT", "AAVE/USDT", "ENS/USDT", "TAO/USDT", "VIRTUAL/USDT", "KAVA/USDT", "SYN/USDT", "ASTER/USDT", "EWY/USDT", "ETHFI/USDT", "ALGO/USDT", "FET/USDT", "THETA/USDT", "LISTA/USDT", "ZEC/USDT", "XLM/USDT", "MMT/USDT", "LDO/USDT", "IOTA/USDT", "SAND/USDT", "MOODENG/USDT", "BIGTIME/USDT", "MANTA/USDT", "ORDI/USDT", "ZRO/USDT", "CRYPTOMCAP/USDT"
]

def analyze_pair(symbol):
    url = "https://binance.com"
    params = {"symbol": symbol, "interval": "15m", "limit": 60}
    try:
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if not isinstance(data, list) or len(data) < 30:
            return None
    except Exception:
        return None

    df = pd.DataFrame(data, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_buy_base", "taker_buy_quote", "ignore"
    ])
    df[["close", "volume", "high", "low"]] = df[["close", "volume", "high", "low"]].astype(float)

    # Calculate 15m EMA 9 & 21
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()

    # Calculate 14-period RSI
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))

    # Relative Volume
    avg_vol = df["volume"].iloc[-22:-2].mean()
    curr_vol = df["volume"].iloc[-2]
    rvol = curr_vol / avg_vol if avg_vol > 0 else 1.0

    last = df.iloc[-2]
    price = df["close"].iloc[-1]
    ema_diff_pct = ((last["ema9"] - last["ema21"]) / last["ema21"]) * 100

    buy_score = 0
    if last["ema9"] > last["ema21"] and 55 <= last["rsi"] <= 72:
        buy_score = (ema_diff_pct * 10) + (rvol * 5) + (last["rsi"] - 50)

    sell_score = 0
    if last["ema9"] < last["ema21"] and 28 <= last["rsi"] <= 45:
        sell_score = (abs(ema_diff_pct) * 10) + (rvol * 5) + (50 - last["rsi"])

    return {
        "symbol": symbol,
        "price": round(price, 4),
        "rsi_15m": round(last["rsi"], 1),
        "rvol": round(rvol, 2),
        "ema_spread_pct": round(ema_diff_pct, 2),
        "buy_score": round(buy_score, 2),
        "sell_score": round(sell_score, 2)
    }

scored_pairs = []
for pair in PAIRS_97:
    res = analyze_pair(pair)
    if res:
        scored_pairs.append(res)
    time.sleep(0.05)

top_5_buy = sorted([p for p in scored_pairs if p["buy_score"] > 0], key=lambda x: x["buy_score"], reverse=True)[:5]
top_5_sell = sorted([p for p in scored_pairs if p["sell_score"] > 0], key=lambda x: x["sell_score"], reverse=True)[:5]

ai_notes = "No strong setups matched criteria right now."
if gemini_key and (top_5_buy or top_5_sell):
    try:
        client = genai.Client(api_key=gemini_key)
        prompt = f"""
        You are an intraday crypto futures analyst. Review these pre-filtered 15-minute setups:
        Top LONG candidates: {top_5_buy}
        Top SHORT candidates: {top_5_sell}
        Write a concise 4-bullet summary highlighting the strongest Long and Short opportunities based on RSI, EMA spread, and Relative Volume.
        """
        ai_notes = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        ).text
    except Exception as e:
        ai_notes = f"AI summary unavailable: {e}"

def make_rows(items, side):
    if not items:
        return "<tr><td colspan='6'>No pairs currently meet strict momentum filters.</td></tr>"
    html = ""
    for item in items:
        color = "#22c55e" if side == "LONG" else "#ef4444"
        html += f"""
        <tr>
            <td><strong>{item['symbol']}</strong></td>
            <td style="color:{color}; font-weight:bold;">{side}</td>
            <td>${item['price']}</td>
            <td>{item['rsi_15m']}</td>
            <td>{item['rvol']}x</td>
            <td>{item['ema_spread_pct']}%</td>
        </tr>"""
    return html

ist_time = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime('%Y-%m-%d %I:%M %p IST')

html_output = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Intraday Futures Screener</title>
    <style>
        body {{ font-family: system-ui, sans-serif; max-width: 900px; margin: 30px auto; padding: 0 15px; background: #0f172a; color: #f8fafc; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0 30px; background: #1e293b; border-radius: 8px; overflow: hidden; }}
        th, td {{ padding: 12px; border-bottom: 1px solid #334155; text-align: left; }}
        th {{ background: #020617; color: #94a3b8; }}
        .ai-box {{ background: #1e293b; padding: 16px; border-left: 4px solid #38bdf8; margin-bottom: 25px; white-space: pre-line; line-height: 1.5; }}
    </style>
</head>
<body>
    <h1>Intraday USDT Futures Screener</h1>
    <p>Scanned {len(scored_pairs)} pairs (15m Timeframe) | Last Updated: <strong>{ist_time}</strong></p>
    
    <div class="ai-box"><strong>Gemini Market Breakdown:</strong><br>{ai_notes}</div>

    <h2>Top 5 BUY (Long) Setups</h2>
    <table>
        <tr><th>Pair</th><th>Direction</th><th>Price</th><th>15m RSI</th><th>Rel. Volume</th><th>EMA 9/21 Spread</th></tr>
        {make_rows(top_5_buy, "LONG")}
    </table>

    <h2>Top 5 SELL (Short) Setups</h2>
    <table>
        <tr><th>Pair</th><th>Direction</th><th>Price</th><th>15m RSI</th><th>Rel. Volume</th><th>EMA 9/21 Spread</th></tr>
        {make_rows(top_5_sell, "SHORT")}
    </table>
    <p><small>Disclaimer: Automated technical screener for educational purposes only. Futures trading carries high risk.</small></p>
</body>
</html>
"""

os.makedirs("docs", exist_ok=True)
with open("docs/index.html", "w", encoding="utf-8") as f:
    f.write(html_output)
