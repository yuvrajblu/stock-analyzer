"""
Indian Stock Analyzer - RSI, MACD, MAs, Volume, Smart Money Concepts,
Liquidity Zones, Swing Stop-loss/Targets, Reversal Probability.

Pydroid 3 version (no Streamlit, no yfinance). Run this file; it writes report.html
and opens it in your browser.

Educational tool only - not investment advice.
"""
import os, time, webbrowser
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import html as _html
from urllib.parse import urlparse, parse_qs, urlencode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.request


# ------------------------------------------------------------------ data
INTERVAL_PERIODS = {
    "1m": ["1d", "5d", "7d"],
    "5m": ["5d", "1mo", "60d"],
    "15m": ["5d", "1mo", "60d"],
    "1h": ["1mo", "3mo", "6mo"],
    "1d": ["6mo", "1y", "2y", "5y"],
}


def parse_chart(js) -> pd.DataFrame:
    res = js["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    idx = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("Asia/Kolkata").tz_localize(None)
    df = pd.DataFrame({"Open": q["open"], "High": q["high"], "Low": q["low"],
                       "Close": q["close"], "Volume": q["volume"]}, index=idx)
    df = df.dropna()
    return df[~df.index.duplicated(keep="last")]


VERSION = "build 12"
FALLBACK_RANGE = {"7d": "5d", "60d": "1mo"}
LAST_ERR = ""


def load(symbol: str, interval: str, period: str) -> pd.DataFrame:
    """Download candles straight from Yahoo's chart endpoint (no yfinance needed)."""
    global LAST_ERR
    sym = urllib.request.quote(symbol)
    last_err = None
    for rng in dict.fromkeys([period, FALLBACK_RANGE.get(period, period)]):
        for host in ("query1", "query2"):
            url = (f"https://{host}.finance.yahoo.com/v8/finance/chart/{sym}"
                   f"?interval={interval}&range={rng}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req, timeout=25) as r:
                    return parse_chart(json.loads(r.read().decode()))
            except Exception as e:
                last_err = e
    LAST_ERR = str(last_err)
    print("Download failed:", last_err)
    return pd.DataFrame()


# ------------------------------------------------------------ indicators
def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n=14):
    pc = df.Close.shift()
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(),
                    (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df):
    df = df.copy()
    for n in (20, 50, 200):
        df[f"SMA{n}"] = df.Close.rolling(n).mean()
    df["EMA9"] = df.Close.ewm(span=9, adjust=False).mean()
    df["EMA21"] = df.Close.ewm(span=21, adjust=False).mean()
    df["RSI"] = rsi(df.Close)
    ema12 = df.Close.ewm(span=12, adjust=False).mean()
    ema26 = df.Close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIG"] = df.MACD.ewm(span=9, adjust=False).mean()
    df["MACD_H"] = df.MACD - df.MACD_SIG
    df["ATR"] = atr(df)
    df["VOL_AVG"] = df.Volume.rolling(20).mean()
    df["RVOL"] = df.Volume / df.VOL_AVG
    return df


# --------------------------------------------------- smart money concepts
def swing_points(df, n=5):
    """Confirmed swing highs/lows (n bars each side)."""
    win = 2 * n + 1
    sh = df.High[df.High == df.High.rolling(win, center=True).max()]
    sl = df.Low[df.Low == df.Low.rolling(win, center=True).min()]
    return sh, sl


def market_structure(df, sh, sl):
    """Trend from last two swings + latest BOS / CHoCH."""
    out = {"trend": "Range", "event": "None"}
    if len(sh) < 2 or len(sl) < 2:
        return out
    hh = sh.iloc[-1] > sh.iloc[-2]
    hl = sl.iloc[-1] > sl.iloc[-2]
    lh = sh.iloc[-1] < sh.iloc[-2]
    ll = sl.iloc[-1] < sl.iloc[-2]
    if hh and hl:
        out["trend"] = "Bullish (HH-HL)"
    elif lh and ll:
        out["trend"] = "Bearish (LH-LL)"
    close = df.Close.iloc[-1]
    if close > sh.iloc[-1]:
        out["event"] = "Bullish BOS" if out["trend"].startswith("Bull") else "Bullish CHoCH"
    elif close < sl.iloc[-1]:
        out["event"] = "Bearish BOS" if out["trend"].startswith("Bear") else "Bearish CHoCH"
    return out


def order_blocks(df, k=1.5, keep=3):
    """Last opposite candle before an impulsive (> k*ATR) move, if unmitigated."""
    bull, bear = [], []
    a = df.ATR.values
    o, c, h, l = df.Open.values, df.Close.values, df.High.values, df.Low.values
    for i in range(2, len(df) - 1):
        if np.isnan(a[i]):
            continue
        rng = h[i] - l[i]
        if rng < k * a[i]:
            continue
        if c[i] > o[i] and c[i - 1] < o[i - 1]:      # bullish impulse
            lo, hi = l[i - 1], h[i - 1]
            if (df.Close.values[i + 1:] > lo).all():  # not closed below
                bull.append((df.index[i - 1], lo, hi))
        elif c[i] < o[i] and c[i - 1] > o[i - 1]:    # bearish impulse
            lo, hi = l[i - 1], h[i - 1]
            if (df.Close.values[i + 1:] < hi).all():
                bear.append((df.index[i - 1], lo, hi))
    return bull[-keep:], bear[-keep:]


def fair_value_gaps(df, keep=3):
    bull, bear = [], []
    h, l = df.High.values, df.Low.values
    for i in range(2, len(df)):
        if l[i] > h[i - 2]:                           # bullish FVG
            zone = (df.index[i - 1], h[i - 2], l[i])
            if i + 1 >= len(df) or l[i + 1:].min() > h[i - 2]:
                bull.append(zone)
        elif h[i] < l[i - 2]:                         # bearish FVG
            zone = (df.index[i - 1], h[i], l[i - 2])
            if i + 1 >= len(df) or h[i + 1:].max() < l[i - 2]:
                bear.append(zone)
    return bull[-keep:], bear[-keep:]


def liquidity_levels(sh, sl, price, tol=0.0015, look=12):
    """Equal highs/lows clusters (stop pools) + last swing extremes."""
    def clusters(s):
        vals = s.iloc[-look:].values
        found = []
        for i in range(len(vals)):
            grp = [v for v in vals if abs(v - vals[i]) / vals[i] <= tol]
            if len(grp) >= 2:
                lvl = float(np.mean(grp))
                if not any(abs(lvl - f) / f <= tol for f in found):
                    found.append(lvl)
        return found
    eqh, eql = clusters(sh), clusters(sl)
    buy_side = sorted({*eqh, *(sh.iloc[-3:].tolist())})    # above = shorts' stops
    sell_side = sorted({*eql, *(sl.iloc[-3:].tolist())})   # below = longs' stops
    return ([x for x in buy_side if x > price],
            [x for x in sell_side if x < price], eqh, eql)


# ------------------------------------------------------- reversal scoring
def reversal_probability(df, sh, sl):
    """Heuristic 0-100 score per direction. NOT a statistical probability."""
    r = df.iloc[-1]
    bear, bull = 0, 0
    notes_bear, notes_bull = [], []

    # 1) RSI extremes
    if r.RSI >= 70:
        pts = min(25, (r.RSI - 70) * 2.5 + 15); bear += pts; notes_bear.append(f"RSI overbought ({r.RSI:.0f})")
    if r.RSI <= 30:
        pts = min(25, (30 - r.RSI) * 2.5 + 15); bull += pts; notes_bull.append(f"RSI oversold ({r.RSI:.0f})")

    # 2) MACD momentum fading
    h = df.MACD_H.iloc[-3:].values
    if len(h) == 3:
        if h[-1] > 0 and h[-1] < h[-2] < h[-3]:
            bear += 15; notes_bear.append("MACD histogram shrinking")
        if h[-1] < 0 and h[-1] > h[-2] > h[-3]:
            bull += 15; notes_bull.append("MACD histogram recovering")
        if df.MACD.iloc[-2] > df.MACD_SIG.iloc[-2] and r.MACD < r.MACD_SIG:
            bear += 10; notes_bear.append("MACD bearish cross")
        if df.MACD.iloc[-2] < df.MACD_SIG.iloc[-2] and r.MACD > r.MACD_SIG:
            bull += 10; notes_bull.append("MACD bullish cross")

    # 3) RSI divergence on last two swings
    if len(sh) >= 2:
        i1, i2 = sh.index[-2], sh.index[-1]
        if sh.iloc[-1] > sh.iloc[-2] and df.RSI[i2] < df.RSI[i1]:
            bear += 20; notes_bear.append("Bearish RSI divergence")
    if len(sl) >= 2:
        i1, i2 = sl.index[-2], sl.index[-1]
        if sl.iloc[-1] < sl.iloc[-2] and df.RSI[i2] > df.RSI[i1]:
            bull += 20; notes_bull.append("Bullish RSI divergence")

    # 4) Liquidity sweep in the last 3 bars (wick beyond swing, close back inside)
    last3 = df.iloc[-3:]
    if len(sh) and ((last3.High > sh.iloc[-1]) & (last3.Close < sh.iloc[-1])).any() \
            and sh.index[-1] < last3.index[0]:
        bear += 25; notes_bear.append("Buy-side liquidity sweep")
    if len(sl) and ((last3.Low < sl.iloc[-1]) & (last3.Close > sl.iloc[-1])).any() \
            and sl.index[-1] < last3.index[0]:
        bull += 25; notes_bull.append("Sell-side liquidity sweep")

    # 5) Rejection wick on high volume
    body = abs(r.Close - r.Open)
    up_w = r.High - max(r.Close, r.Open)
    lo_w = min(r.Close, r.Open) - r.Low
    if r.RVOL >= 1.5:
        if up_w > 2 * max(body, 1e-9):
            bear += 15; notes_bear.append(f"Upper rejection wick, RVOL {r.RVOL:.1f}x")
        if lo_w > 2 * max(body, 1e-9):
            bull += 15; notes_bull.append(f"Lower rejection wick, RVOL {r.RVOL:.1f}x")

    return min(bull, 100), min(bear, 100), notes_bull, notes_bear


# ---------------------------------------------------- swing trade planner
def trade_plan(df, sh, sl, liq_up, liq_dn, bias_long):
    r = df.iloc[-1]
    price, a = r.Close, r.ATR
    if bias_long:
        base = sl[sl < price]
        struct = base.iloc[-1] - 0.25 * a if len(base) else price - 1.5 * a
        sl_price = min(struct, price - 1.0 * a)
        sl_price = max(sl_price, price - 3 * a)
        risk = price - sl_price
        t1, t2, t3 = price + 1.5 * risk, price + 2.5 * risk, price + 3.5 * risk
        liq_t = liq_up[0] if liq_up else None
    else:
        base = sh[sh > price]
        struct = base.iloc[-1] + 0.25 * a if len(base) else price + 1.5 * a
        sl_price = max(struct, price + 1.0 * a)
        sl_price = min(sl_price, price + 3 * a)
        risk = sl_price - price
        t1, t2, t3 = price - 1.5 * risk, price - 2.5 * risk, price - 3.5 * risk
        liq_t = liq_dn[-1] if liq_dn else None
    return dict(side="LONG" if bias_long else "SHORT", entry=price, sl=sl_price,
                risk=risk, t1=t1, t2=t2, t3=t3, liq_target=liq_t)


def bias_score(df, struct):
    r = df.iloc[-1]
    s = 0
    s += 1 if r.Close > r.SMA50 else -1 if not np.isnan(r.SMA50) else 0
    s += 1 if r.Close > r.SMA200 else -1 if not np.isnan(r.SMA200) else 0
    s += 1 if r.EMA9 > r.EMA21 else -1
    s += 1 if r.MACD_H > 0 else -1
    s += 1 if r.RSI > 50 else -1
    if struct["trend"].startswith("Bull"): s += 2
    if struct["trend"].startswith("Bear"): s -= 2
    return s


# ------------------------------------------------------------------ chart
def merge_levels(levels, tol=0.001):
    out = []
    for lv in sorted(levels):
        if out and abs(lv - out[-1]) / out[-1] <= tol:
            out[-1] = (out[-1] + lv) / 2
        else:
            out.append(lv)
    return out


def structure_events(df, sh, sl, n):
    """BOS / CHoCH events: (swing_time, level, break_time, kind, direction)."""
    idx = df.index
    pos_h = {idx.get_loc(t): v for t, v in sh.items()}
    pos_l = {idx.get_loc(t): v for t, v in sl.items()}
    close = df.Close.values
    trend, last_h, last_l, events = None, None, None, []
    for i in range(len(df)):
        p = i - n                      # a swing is only known n bars later
        if p >= 0:
            if p in pos_h: last_h = (p, pos_h[p])
            if p in pos_l: last_l = (p, pos_l[p])
        if last_h is not None and close[i] > last_h[1]:
            if trend is not None:
                events.append((idx[last_h[0]], last_h[1], idx[i], "CHoCH" if trend == "bear" else "BOS", "bull"))
            trend, last_h = "bull", None
        elif last_l is not None and close[i] < last_l[1]:
            if trend is not None:
                events.append((idx[last_l[0]], last_l[1], idx[i], "CHoCH" if trend == "bull" else "BOS", "bear"))
            trend, last_l = "bear", None
    return events


INDIAN_INDEXES = ("^NSEI", "^NSEBANK", "^BSESN", "^INDIAVIX")


def market_of(symbol):
    if symbol.endswith((".NS", ".BO")) or symbol in INDIAN_INDEXES or symbol.startswith("^CNX"):
        return "nse"
    return "crypto" if symbol.endswith("-USD") else "world"


def future_times(index, interval, k, market="nse"):
    """Next k bar times in trading time (skips weekends and after-hours), used for right-hand padding."""
    last, out = index[-1], []
    if interval == "1wk":
        return [last + pd.Timedelta(days=7 * (i + 1)) for i in range(k)]
    if interval == "1d":
        t = last
        while len(out) < k:
            t = t + pd.Timedelta(days=1)
            if t.weekday() < 5 or market == "crypto":
                out.append(t)
        return out
    step = pd.Timedelta(minutes={"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}[interval])
    t = last
    while len(out) < k:
        t = t + step
        if market != "nse":
            out.append(t)
            continue
        mm = t.hour * 60 + t.minute
        if t.weekday() >= 5 or mm < 555 or mm >= 930:      # outside 09:15-15:30 Mon-Fri
            d = t.normalize()
            if not (t.weekday() < 5 and mm < 555):
                d += pd.Timedelta(days=1)
            while d.weekday() >= 5:
                d += pd.Timedelta(days=1)
            t = d + pd.Timedelta(hours=9, minutes=15)
        out.append(t)
    return out


def build_chart(df, sh, sl, obs, fvgs, events, liq_up, liq_dn, plan, interval,
                bars=150, clean=True, interactive=True, market="nse", gift=0.0, sigs=None, mc=None, fcast=True):
    """df = ALL bars (so you can zoom out / pan back); the first view shows the last `bars`."""
    intraday = interval not in ("1d", "1wk")
    wi = max(0, len(df) - bars)
    wstart, x1 = df.index[wi], df.index[-1]
    win = df.iloc[wi:]
    price = df.Close.iloc[-1]
    lo_v, hi_v = win.Low.min() * 0.99, win.High.max() * 1.01
    has_vol = df.Volume.sum() > 0
    rows = 4 if has_vol else 3
    heights = [0.56, 0.12, 0.16, 0.16] if has_vol else [0.64, 0.18, 0.18]
    r_rsi, r_macd = (3, 4) if has_vol else (2, 3)
    H_f = mc["pct"].shape[1] if (fcast and mc is not None) else 0
    k_init = max(6, int(round(0.15 * len(win))), min(H_f + 3, max(6, len(win))))   # blank bars shown at first
    k_max = max(30, int(round(0.8 * len(win))), H_f + 10, k_init + 5)              # how far you can go right
    fut = future_times(df.index, interval, k_max, market)
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                        row_heights=heights, vertical_spacing=0.03)

    fig.add_trace(go.Candlestick(x=df.index, open=df.Open, high=df.High, low=df.Low,
                                 close=df.Close, name="Price", showlegend=False), row=1, col=1)
    mas = [("SMA20", "#f59e0b"), ("SMA50", "#3b82f6")] + ([] if clean else [("SMA200", "#a855f7")])
    for col, color in mas:
        fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col,
                                 line=dict(width=1.6, color=color)), row=1, col=1)

    def tag(x, y, text, color, ay):
        fig.add_annotation(x=x, y=y, text=text, showarrow=True, arrowhead=2, arrowwidth=1,
                           arrowcolor=color, ax=0, ay=ay, font=dict(size=11, color=color),
                           bgcolor="rgba(0,0,0,0.7)", bordercolor=color, borderwidth=1,
                           borderpad=2, row=1, col=1)

    def pick(zs, n):
        zs = [z for z in zs if z[2] >= win.Low.min() * 0.995 and z[1] <= win.High.max() * 1.005
              and abs((z[1] + z[2]) / 2 - price) / price <= (0.03 if clean else 0.06)]
        zs.sort(key=lambda z: abs((z[1] + z[2]) / 2 - price))
        return zs[:n]

    n_ob, n_fvg = (1, 1) if clean else (3, 3)
    for zs, fill, label, col, ay in (
            (pick(obs[0], n_ob), "rgba(34,197,94,.25)", "Demand OB", "#4ade80", 45),
            (pick(obs[1], n_ob), "rgba(239,68,68,.25)", "Supply OB", "#f87171", -45),
            (pick(fvgs[0], n_fvg), "rgba(56,189,248,.20)", "Bull FVG", "#38bdf8", 75),
            (pick(fvgs[1], n_fvg), "rgba(251,146,60,.20)", "Bear FVG", "#fb923c", -75)):
        for t, lo, hi in zs:
            fig.add_shape(type="rect", x0=t, x1=x1, y0=lo, y1=hi, fillcolor=fill,
                          line=dict(width=0), layer="below", row=1, col=1)
            tag(max(t, wstart), lo if ay > 0 else hi, label, col, ay)

    evs = [e for e in events if e[2] >= wstart] if clean else list(events)
    evs = [e for e in evs if (not clean) or lo_v <= e[1] <= hi_v][-(2 if clean else 10):]
    for st, lv, bt, kind, d in evs:
        c = "#f59e0b" if kind == "CHoCH" else "#a78bfa"
        fig.add_shape(type="line", x0=st, x1=bt, y0=lv, y1=lv,
                      line=dict(color=c, width=1.4, dash="dash"), row=1, col=1)
        tag(bt, lv, kind + (" ▲" if d == "bull" else " ▼"), c, -38 if d == "bull" else 38)

    keep = 2 if clean else 6
    up = [x for x in merge_levels(liq_up) if x <= price * 1.03][:keep]
    dn = [x for x in merge_levels(liq_dn) if x >= price * 0.97][-keep:]
    for lv in up:
        fig.add_hline(y=lv, line=dict(color="rgba(239,68,68,.6)", width=1, dash="dot"),
                      annotation_text=f"BSL {lv:,.0f}", annotation_position="top right",
                      annotation_font=dict(size=10, color="#fca5a5"), row=1, col=1)
    for lv in dn:
        fig.add_hline(y=lv, line=dict(color="rgba(34,197,94,.6)", width=1, dash="dot"),
                      annotation_text=f"SSL {lv:,.0f}", annotation_position="bottom right",
                      annotation_font=dict(size=10, color="#86efac"), row=1, col=1)

    shv = sh[sh.index >= wstart].iloc[-6:] if clean else sh.iloc[-60:]
    slv = sl[sl.index >= wstart].iloc[-6:] if clean else sl.iloc[-60:]
    fig.add_trace(go.Scatter(x=shv.index, y=shv.values, mode="markers", showlegend=False,
                             marker=dict(symbol="triangle-down", size=9, color="#ef4444")), row=1, col=1)
    fig.add_trace(go.Scatter(x=slv.index, y=slv.values, mode="markers", showlegend=False,
                             marker=dict(symbol="triangle-up", size=9, color="#22c55e")), row=1, col=1)

    if H_f:
        P_, base_ = mc["pct"], mc["price"]
        xs_ = [df.index[-1]] + list(fut[:H_f])
        for hi_i, lo_i, col_ in ((4, 0, "rgba(59,130,246,0.14)"), (3, 1, "rgba(59,130,246,0.26)")):
            fig.add_trace(go.Scatter(x=xs_, y=[base_] + list(P_[hi_i]), mode="lines", line=dict(width=0),
                                     showlegend=False, hoverinfo="skip"), row=1, col=1)
            fig.add_trace(go.Scatter(x=xs_, y=[base_] + list(P_[lo_i]), mode="lines", fill="tonexty", fillcolor=col_,
                                     line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=xs_, y=[base_] + list(P_[2]), mode="lines", name="Forecast median",
                                 line=dict(color="#e5e7eb", width=1.2, dash="dot")), row=1, col=1)
        fo, fh, fl, fc_ = forecast_candles(df, mc, H_f)
        fig.add_trace(go.Candlestick(x=list(fut[:H_f]), open=fo, high=fh, low=fl, close=fc_,
                                     name="Forecast candles (illustrative)", opacity=0.85,
                                     increasing=dict(line=dict(color="#4ade80", width=1), fillcolor="rgba(74,222,128,0.30)"),
                                     decreasing=dict(line=dict(color="#f87171", width=1), fillcolor="rgba(248,113,113,0.30)")),
                      row=1, col=1)
        fig.add_annotation(x=fut[min(H_f - 1, 2)], y=float(np.max(P_[4])), text="Forecast (estimate)", showarrow=False,
                           font=dict(size=11, color="#93c5fd"), bgcolor="rgba(0,0,0,0.5)", row=1, col=1)

    if sigs:
        atr_v, lowv, highv, closev = df.ATR.values, df.Low.values, df.High.values, df.Close.values
        off = lambda i: 0.7 * atr_v[i] if np.isfinite(atr_v[i]) else 0.0
        STY = {"Long entry": ("triangle-up", "#22c55e", -1, 15), "Long exit": ("x", "#86efac", 1, 12),
               "Short entry": ("triangle-down", "#ef4444", 1, 15), "Short exit": ("x", "#fca5a5", -1, 12)}
        evs_ = []
        for t in sigs:
            lg = t["side"] == "long"
            evs_.append(dict(i=t["i0"], kind="Long entry" if lg else "Short entry", t=t))
            if not t["open"]:
                evs_.append(dict(i=t["i1"], kind="Long exit" if lg else "Short exit", t=t))
        for kind, (sym_, col, direc, size) in STY.items():
            sel_ = [e for e in evs_ if e["kind"] == kind]
            if not sel_:
                continue
            ys = [(lowv[e["i"]] - off(e["i"])) if direc < 0 else (highv[e["i"]] + off(e["i"])) for e in sel_]
            txt = []
            for e in sel_:
                t = e["t"]
                if "entry" in kind:
                    txt.append(f"{kind} (score {t['score']:+.0f}): " + ", ".join(t["why"]) +
                               f" | stop {t['stop']:,.2f}, target {t['tgt']:,.2f}")
                else:
                    txt.append(f"{kind}: {EXIT_TEXT[t['reason']]} | result {t['R']:+.2f}R")
            mk = dict(symbol=sym_, size=size, color=col, line=dict(color=col if sym_ == "x" else "white", width=3 if sym_ == "x" else 1))
            fig.add_trace(go.Scatter(x=[df.index[e["i"]] for e in sel_], y=ys, mode="markers", name=kind, marker=mk,
                                     hovertext=txt, hoverinfo="text"), row=1, col=1)
        shown = [t for t in sigs if t["open"] or (t["i1"] is not None and t["i1"] >= wi)][-(6 if clean else 30):]
        for good, col in ((True, "#22c55e"), (False, "#ef4444")):
            xs_, ys_ = [], []
            for t in shown:
                if t["open"] or (t["R"] > 0) != good:
                    continue
                xs_ += [df.index[t["i0"]], df.index[t["i1"]], None]
                ys_ += [t["p0"], t["p1"], None]
            if xs_:
                fig.add_trace(go.Scatter(x=xs_, y=ys_, mode="lines", showlegend=False, hoverinfo="skip",
                                         line=dict(color=col, width=1.6, dash="dot")), row=1, col=1)
        if sigs[-1]["open"]:
            t = sigs[-1]
            x0, x1_ = df.index[t["i0"]], df.index[-1]
            for lvl, col in ((t["stop"], "#ef4444"), (t["tgt"], "#22c55e")):
                fig.add_trace(go.Scatter(x=[x0, x1_], y=[lvl, lvl], mode="lines", showlegend=False, hoverinfo="skip",
                                         line=dict(color=col, width=1.2, dash="dash")), row=1, col=1)
        for e in [q for q in evs_ if q["i"] >= wi][-(4 if clean else 14):]:
            sym_, col, direc, size = STY[e["kind"]]
            yv = (lowv[e["i"]] - off(e["i"])) if direc < 0 else (highv[e["i"]] + off(e["i"]))
            fig.add_annotation(x=df.index[e["i"]], y=yv, text="<b>" + e["kind"].upper() + "</b>", showarrow=False,
                               yshift=-20 if direc < 0 else 20, font=dict(size=11, color=col), row=1, col=1)

    for key, color, dash, name in (("sl", "#ef4444", "solid", "SL"), ("t1", "#22c55e", "dash", "T1"),
                                   ("t2", "#16a34a", "dash", "T2")):
        v = plan[key]
        if lo_v <= v <= hi_v:
            fig.add_hline(y=v, line=dict(color=color, width=1.4, dash=dash),
                          annotation_text=f"{name} {v:,.0f}", annotation_position="top left",
                          annotation_font=dict(size=11, color=color), row=1, col=1)

    if has_vol:
        vcol = np.where(df.Close >= df.Open, "#22c55e", "#ef4444")
        fig.add_trace(go.Bar(x=df.index, y=df.Volume, marker_color=vcol, opacity=0.6,
                             showlegend=False, name="Volume"), row=2, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df.VOL_AVG, showlegend=False, name="Vol avg",
                                 line=dict(color="#f59e0b", width=1)), row=2, col=1)

    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(255,255,255,0.04)", line_width=0, row=r_rsi, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df.RSI, name="RSI",
                             line=dict(color="#a855f7", width=1.6)), row=r_rsi, col=1)
    for y in (30, 70):
        fig.add_hline(y=y, line=dict(color="gray", dash="dash", width=1), row=r_rsi, col=1)
    fig.update_yaxes(range=[0, 100], row=r_rsi, col=1)

    hcol = np.where(df.MACD_H >= 0, "rgba(34,197,94,.6)", "rgba(239,68,68,.6)")
    fig.add_trace(go.Bar(x=df.index, y=df.MACD_H, marker_color=hcol, showlegend=False,
                         name="MACD hist"), row=r_macd, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df.MACD, name="MACD",
                             line=dict(color="#3b82f6", width=1.4)), row=r_macd, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df.MACD_SIG, name="Signal",
                             line=dict(color="#f59e0b", width=1.4)), row=r_macd, col=1)

    rb = [] if (interval == "1wk" or market == "crypto") else [dict(bounds=["sat", "mon"])]
    if intraday and market == "nse":
        rb.append(dict(bounds=[15.5, 9.25], pattern="hour"))
    if gift and lo_v <= gift <= hi_v:
        fig.add_hline(y=gift, line=dict(color="#f97316", width=1.6, dash="dashdot"),
                      annotation_text=f"GIFT Nifty {gift:,.0f}", annotation_position="top left",
                      annotation_font=dict(size=11, color="#fdba74"), row=1, col=1)
    init = [str(wstart)[:19], str(fut[k_init - 1])[:19]]
    futs = [str(t)[:19] for t in fut]
    fig.update_xaxes(rangebreaks=rb, rangeslider_visible=False, showgrid=False, range=init)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", fixedrange=True)  # y is auto-fitted by the page script
    y_lo, y_hi = win.Low.min(), win.High.max()
    if H_f:
        y_lo, y_hi = min(y_lo, float(np.min(mc["pct"][0]))), max(y_hi, float(np.max(mc["pct"][4])))
    span_w = max(y_hi - y_lo, price * 0.001)
    fig.update_yaxes(range=[y_lo - 0.08 * span_w, y_hi + 0.08 * span_w], row=1, col=1)
    fig.update_layout(height=900 if has_vol else 820, margin=dict(l=8, r=8, t=40, b=8),
                      template="plotly_dark", dragmode=False,
                      hovermode="x", xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.04, x=0, font=dict(size=11)))
    return fig, init, futs



# ------------------------------------------------------------- forecasting
def horizon_text(interval, h):
    mins = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}
    if interval in mins:
        tot = h * mins[interval]
        return (f"about {tot / 375:.1f} trading days" if tot >= 375 else f"about {tot / 60:.1f} trading hours")
    return f"{h} trading days" if interval == "1d" else f"{h} weeks"


def _first_hit(paths, level, up):
    cond = (paths >= level) if up else (paths <= level)
    return np.where(cond.any(axis=1), cond.argmax(axis=1), 10 ** 9)


def monte_carlo(df, plan, liq_up, liq_dn, horizon, n=4000, seed=7):
    """Bootstrap simulation of future closes (zero drift, volatility from recent bars)."""
    close = df.Close.values
    r = np.diff(np.log(close))[-1500:]
    r = r[np.isfinite(r)]
    r = r - r.mean()
    sig_all = r.std() or 1e-9
    sig_recent = r[-20:].std() if len(r) >= 20 else sig_all
    scale = float(np.clip(0.5 * (1 + sig_recent / sig_all), 0.6, 1.6))
    rng = np.random.default_rng(seed)
    paths = close[-1] * np.exp(np.cumsum(r[rng.integers(0, len(r), size=(n, horizon))] * scale, axis=1))
    long = plan["side"] == "LONG"
    sl_i = _first_hit(paths, plan["sl"], not long)
    out = {"paths": paths, "price": close[-1], "scale": scale,
           "pct": np.percentile(paths, [5, 25, 50, 75, 95], axis=0)}
    for key in ("t1", "t2"):
        ti = _first_hit(paths, plan[key], long)
        out[key] = float(np.mean(ti < sl_i))
    ti1 = _first_hit(paths, plan["t1"], long)
    out["sl_first"] = float(np.mean((sl_i <= ti1) & (sl_i < 10 ** 9)))
    out["neither"] = float(np.mean((sl_i >= 10 ** 9) & (ti1 >= 10 ** 9)))
    out["bsl"] = (liq_up[0], float(np.mean(paths.max(axis=1) >= liq_up[0]))) if liq_up else None
    out["ssl"] = (liq_dn[-1], float(np.mean(paths.min(axis=1) <= liq_dn[-1]))) if liq_dn else None
    return out


def analog_stats(df, plan, horizon):
    """What happened after past bars with a similar setup on this same chart."""
    n = len(df)
    if n < horizon + 80:
        return None
    close, hi, lo, atrv = df.Close.values, df.High.values, df.Low.values, df.ATR.values
    feats = np.column_stack([(df.Close > df.SMA50).values.astype(int), (df.MACD_H > 0).values.astype(int),
                             np.digitize(df.RSI.values, [40, 60]), (df.EMA9 > df.EMA21).values.astype(int)])
    names = ["price vs SMA50", "MACD side", "RSI zone", "EMA9 vs EMA21"]
    valid = (~df.SMA50.isna() & ~df.ATR.isna() & ~df.RSI.isna()).values[:n - horizon]
    last = feats[-1]
    for k in (4, 3, 2, 1):
        m = valid.copy()
        for j in range(k):
            m &= feats[:n - horizon, j] == last[j]
        if m.sum() >= 30:
            break
    idxs = np.where(m)[0]
    if len(idxs) == 0:
        return None
    fwd = close[idxs + horizon] / close[idxs] - 1
    allv = np.where(valid)[0]
    base_up = float(np.mean(close[allv + horizon] > close[allv])) if len(allv) else float("nan")
    long = plan["side"] == "LONG"
    risk_atr = plan["risk"] / df.ATR.iloc[-1] if df.ATR.iloc[-1] > 0 else 1.0
    t1c = t2c = slc = 0
    for i in idxs:
        R, e = risk_atr * atrv[i], close[i]
        hw, lw = hi[i + 1:i + 1 + horizon], lo[i + 1:i + 1 + horizon]
        up_lvl = lambda x: np.where((hw >= x).any(), (hw >= x).argmax(), 10 ** 9)
        dn_lvl = lambda x: np.where((lw <= x).any(), (lw <= x).argmax(), 10 ** 9)
        if long:
            t1, t2, sl = up_lvl(e + 1.5 * R), up_lvl(e + 2.5 * R), dn_lvl(e - R)
        else:
            t1, t2, sl = dn_lvl(e - 1.5 * R), dn_lvl(e - 2.5 * R), up_lvl(e + R)
        t1c += t1 < sl
        t2c += t2 < sl
        slc += (sl <= t1) and (sl < 10 ** 9)
    c = len(idxs)
    return {"n": c, "used": names[:k], "up": float(np.mean(fwd > 0)), "med": float(np.median(fwd)),
            "p10": float(np.percentile(fwd, 10)), "p90": float(np.percentile(fwd, 90)),
            "base_up": base_up, "t1": t1c / c, "t2": t2c / c, "sl": slc / c}


def outlook(an):
    if an is None or an["n"] < 30:
        return "No clear edge", "Low", "Too few similar past setups on this chart to lean either way."
    edge = an["up"] - 0.5
    if edge >= 0.10: lab = "Bullish lean"
    elif edge >= 0.04: lab = "Slight bullish lean"
    elif edge > -0.04: lab = "No clear edge (about 50/50)"
    elif edge > -0.10: lab = "Slight bearish lean"
    else: lab = "Bearish lean"
    conf = "Medium" if abs(edge) >= 0.04 and an["n"] >= 60 else "Low"
    return lab, conf, f"Based on {an['n']} similar past setups (overlapping windows, so the true sample is smaller)."



def forecast_candles(df, mc, H):
    """One typical simulated path (closest to the median path), drawn as candles with historical wick sizes."""
    paths, med = mc["paths"][:, :H], mc["pct"][2, :H]
    path = paths[int(((paths - med) ** 2).sum(axis=1).argmin())]
    o = np.concatenate([[mc["price"]], path[:-1]])
    body_hi, body_lo = np.maximum(df.Open, df.Close), np.minimum(df.Open, df.Close)
    uw = float(np.median((df.High - body_hi).values[-300:]))
    lw = float(np.median((body_lo - df.Low).values[-300:]))
    return list(o), list(np.maximum(o, path) + uw), list(np.minimum(o, path) - lw), list(path)


def forecast_fig(plan, mc, H):
    pct = np.hstack([np.full((5, 1), mc["price"]), mc["pct"]])
    x = list(range(H + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=pct[4], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=pct[0], fill="tonexty", fillcolor="rgba(59,130,246,0.15)",
                             line=dict(width=0), name="90% range"))
    fig.add_trace(go.Scatter(x=x, y=pct[3], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=pct[1], fill="tonexty", fillcolor="rgba(59,130,246,0.30)",
                             line=dict(width=0), name="50% range"))
    fig.add_trace(go.Scatter(x=x, y=pct[2], line=dict(color="#e5e7eb", width=2), name="Median"))
    lo_b, hi_b = pct[0].min() * 0.997, pct[4].max() * 1.003
    for key, col, name in (("sl", "#ef4444", "SL"), ("t1", "#22c55e", "T1"), ("t2", "#16a34a", "T2")):
        if lo_b <= plan[key] <= hi_b:
            fig.add_hline(y=plan[key], line=dict(color=col, dash="dash", width=1.2),
                          annotation_text=f"{name} {plan[key]:,.0f}", annotation_position="top left",
                          annotation_font=dict(size=11, color=col))
    fig.update_layout(template="plotly_dark", height=340, margin=dict(l=8, r=8, t=24, b=30),
                      xaxis_title="bars ahead", legend=dict(orientation="h", y=1.1, x=0),
                      yaxis=dict(range=[lo_b, hi_b]))
    return fig


def forecast_section(p, df, plan, liq_up, liq_dn, mc=None):
    H = p["horizon"]
    mc = mc if mc is not None else monte_carlo(df, plan, liq_up, liq_dn, H)
    an = analog_stats(df, plan, H)
    lab, conf, why = outlook(an)
    pr, pc = mc["price"], mc["pct"][:, -1]
    chg = lambda v: f"{(v / pr - 1) * 100:+.2f}%"
    pct_ = lambda v: f"{v * 100:.0f}%"
    side = plan["side"]
    ht = horizon_text(p["interval"], H)
    r1 = [["Likely range (middle 50% of outcomes)", f"{fmt(pc[1])} to {fmt(pc[3])}", f"{chg(pc[1])} to {chg(pc[3])}"],
          ["Wide range (90% of outcomes)", f"{fmt(pc[0])} to {fmt(pc[4])}", f"{chg(pc[0])} to {chg(pc[4])}"],
          ["Median outcome", fmt(pc[2]), chg(pc[2])]]
    r2 = [[f"Target 1 ({fmt(plan['t1'])}) reached before stop", pct_(mc["t1"])],
          [f"Target 2 ({fmt(plan['t2'])}) reached before stop", pct_(mc["t2"])],
          [f"Stop-loss ({fmt(plan['sl'])}) hit first", pct_(mc["sl_first"])],
          ["Neither reached within the forecast window", pct_(mc["neither"])]]
    if mc["bsl"]: r2.append([f"Touches buy-side liquidity {fmt(mc['bsl'][0])}", pct_(mc["bsl"][1])])
    if mc["ssl"]: r2.append([f"Touches sell-side liquidity {fmt(mc['ssl'][0])}", pct_(mc["ssl"][1])])
    if an:
        r3 = [["Similar setups found", f"{an['n']} (matched on: {', '.join(an['used'])})"],
              ["Closed higher after the window", f"{pct_(an['up'])}  (all bars on this chart: {pct_(an['base_up'])})"],
              ["Typical change (median)", f"{an['med'] * 100:+.2f}%"],
              ["Spread (10th to 90th percentile)", f"{an['p10'] * 100:+.2f}% to {an['p90'] * 100:+.2f}%"],
              [f"Past {side} plan: Target 1 before stop", pct_(an['t1'])],
              [f"Past {side} plan: Target 2 before stop", pct_(an['t2'])],
              [f"Past {side} plan: stop hit first", pct_(an['sl'])]]
        hist = table(r3, ["Historical look-alike setups", "Result"])
    else:
        hist = "<div>Not enough history for look-alike analysis. Choose a longer period.</div>"
    warn = ""
    if (("Bullish" in lab and side == "SHORT") or ("Bearish" in lab and side == "LONG")):
        warn = (f"<div style='color:#fbbf24'><b>Note:</b> the look-alike outlook ({lab.lower()}) points the opposite way "
                f"to the {side} swing plan. Treat the plan with extra caution.</div>")
    fig = forecast_fig(plan, mc, H)
    fan = fig.to_html(full_html=False, include_plotlyjs="cdn", div_id="fan",
                      config={"displayModeBar": False, "staticPlot": True})
    return f"""<h2>Forecast and probabilities</h2>
<div>Window: next <b>{H}</b> {p['interval']} bars ({ht}). Plan tested: <b>{side}</b>.</div>
<div class="big">Outlook: <b>{lab}</b> &nbsp; Confidence: <b>{conf}</b></div>
<div>{why}</div>
{warn}
{fan}
{table(r1, ['Simulated price range', 'Price', 'Change'])}
{table(r2, ['Simulated chance (4,000 random paths)', 'Probability'])}
{hist}
<div><i>How to read this: the simulation shows how far price could plausibly move, using recent volatility and no assumed trend,
so it does not know the direction. The look-alike table shows what actually followed similar setups on this chart.
A {side} plan with a 1.5 to 1 reward-to-risk ratio needs to reach Target 1 before the stop about 40% of the time just to break even.
These are estimates from past behaviour, not predictions or advice. News and gaps can break any pattern.</i></div>"""



# --------------------------------------------------------------- sectors
SECTORS = {
    "IT": ["TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM"],
    "Private Banks": ["HDFCBANK", "ICICIBANK", "AXISBANK", "KOTAKBANK", "INDUSINDBK"],
    "PSU Banks": ["SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK"],
    "Financial Services": ["BAJFINANCE", "BAJAJFINSV", "HDFCLIFE", "SBILIFE", "SHRIRAMFIN"],
    "Auto": ["MARUTI", "M&M", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO", "TVSMOTOR"],
    "Pharma & Healthcare": ["SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "APOLLOHOSP", "LUPIN"],
    "FMCG": ["HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "TATACONSUM", "DABUR"],
    "Metals & Mining": ["TATASTEEL", "JSWSTEEL", "HINDALCO", "VEDL", "JINDALSTEL", "NMDC"],
    "Oil, Gas & Energy": ["RELIANCE", "ONGC", "BPCL", "IOC", "COALINDIA", "GAIL"],
    "Power": ["NTPC", "POWERGRID", "TATAPOWER", "ADANIGREEN", "ADANIPOWER"],
    "Capital Goods & Infra": ["LT", "ADANIPORTS", "SIEMENS", "ABB", "BHEL", "HAL"],
    "Cement": ["ULTRACEMCO", "GRASIM", "AMBUJACEM", "SHREECEM", "DALBHARAT"],
    "Telecom": ["BHARTIARTL", "IDEA", "INDUSTOWER"],
    "Realty": ["DLF", "GODREJPROP", "LODHA", "OBEROIRLTY", "PRESTIGE"],
    "Consumer & Retail": ["TITAN", "TRENT", "ASIANPAINT", "DMART", "JUBLFOOD"],
}
PERIOD_LABEL = {"d1": "1 Day", "w1": "1 Week", "m1": "1 Month", "m3": "3 Months"}
_sector_cache = {}


def _changes(c):
    def ch(k):
        k = min(k, len(c) - 1)
        return (c[-1] / c[-1 - k] - 1) * 100 if k >= 1 else float("nan")
    return {"d1": ch(1), "w1": ch(5), "m1": ch(21), "m3": ch(63)}


def sector_data():
    """Daily % change of the main stocks in each sector. Returns (DataFrame, nifty_changes, as_of) or None."""
    import concurrent.futures as cf
    syms = sorted({s for v in SECTORS.values() for s in v})

    def one(s):
        try:
            return s, load(s + ".NS", "1d", "6mo")
        except Exception:
            return s, None
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        res = dict(ex.map(one, syms))
    rows = []
    for sec, lst in SECTORS.items():
        for s in lst:
            d = res.get(s)
            if d is None or len(d) < 3:
                continue
            c = d.Close.values
            rows.append(dict(sector=sec, symbol=s, price=float(c[-1]), asof=str(d.index[-1])[:10], **_changes(c)))
    if not rows:
        return None
    nd = load("^NSEI", "1d", "6mo")
    nifty = _changes(nd.Close.values) if len(nd) > 3 else {k: float("nan") for k in PERIOD_LABEL}
    df = pd.DataFrame(rows)
    return df, nifty, f"{len(df)} of {len(syms)} stocks loaded, latest session {df['asof'].max()}"


def sector_data_cached(ttl=600):
    now = time.time()
    if "v" in _sector_cache and now - _sector_cache["t"] < ttl:
        return _sector_cache["v"]
    v = sector_data()
    if v is not None:
        _sector_cache.update(t=now, v=v)
    return v


def sector_html(df, nifty, note, key="d1"):
    lab = PERIOD_LABEL[key]
    g = df.groupby("sector")[key]
    summ = pd.DataFrame({"avg": g.mean(), "up": g.apply(lambda x: int((x > 0).sum())), "n": g.count()})
    summ = summ.sort_values("avg", ascending=False)
    nf = nifty.get(key, float("nan"))
    cls = lambda v: "pos" if v >= 0 else "neg"
    best, worst = summ.index[0], summ.index[-1]
    head = (f"<div class='big'>Sector performance: {lab}</div>"
            f"<div>Leading: <b>{best}</b> <span class='{cls(summ.avg.iloc[0])}'>{summ.avg.iloc[0]:+.2f}%</span> &nbsp;|&nbsp; "
            f"Lagging: <b>{worst}</b> <span class='{cls(summ.avg.iloc[-1])}'>{summ.avg.iloc[-1]:+.2f}%</span> &nbsp;|&nbsp; "
            f"Nifty 50: <span class='{cls(nf)}'>{nf:+.2f}%</span></div>"
            f"<div style='color:#9ca3af'>{note}. Sector % = average of its listed stocks (equal weight).</div>")
    fig = go.Figure(go.Bar(x=summ.avg.values, y=list(summ.index), orientation="h",
                           marker_color=["#22c55e" if v >= 0 else "#ef4444" for v in summ.avg.values],
                           text=[f"{v:+.2f}%" for v in summ.avg.values], textposition="auto"))
    fig.update_layout(template="plotly_dark", height=60 + 34 * len(summ), margin=dict(l=8, r=8, t=10, b=24),
                      yaxis=dict(autorange="reversed"), xaxis_title=f"% change ({lab})")
    chart = fig.to_html(full_html=False, include_plotlyjs="cdn", div_id="secbar",
                        config={"displayModeBar": False, "staticPlot": True})
    blocks = ""
    for i, (sec, r) in enumerate(summ.iterrows()):
        sub = df[df.sector == sec].sort_values(key, ascending=False)
        rows = "".join(f"<tr><td>{x.symbol}</td><td>{x.price:,.2f}</td>"
                       f"<td class='{cls(x[key])}'>{x[key]:+.2f}%</td></tr>" for _, x in sub.iterrows())
        rel = r.avg - nf
        blocks += (f"<details{' open' if i < 2 else ''}><summary><b>{sec}</b> "
                   f"<span class='{cls(r.avg)}'>{r.avg:+.2f}%</span> &nbsp; {int(r.up)}/{int(r.n)} stocks up "
                   f"&nbsp; <span class='{cls(rel)}'>{rel:+.2f}% vs Nifty</span></summary>"
                   f"<table><tr><th>Stock</th><th>Price</th><th>{lab}</th></tr>{rows}</table></details>")
    top = df.sort_values(key, ascending=False)
    mk = lambda d: "".join(f"<tr><td>{x.symbol}</td><td>{x.sector}</td><td class='{cls(x[key])}'>{x[key]:+.2f}%</td></tr>"
                           for _, x in d.iterrows())
    movers = (f"<h3>Top 5 gainers</h3><table><tr><th>Stock</th><th>Sector</th><th>{lab}</th></tr>{mk(top.head(5))}</table>"
              f"<h3>Top 5 losers</h3><table><tr><th>Stock</th><th>Sector</th><th>{lab}</th></tr>{mk(top.tail(5).iloc[::-1])}</table>")
    style = ("<style>.pos{color:#4ade80}.neg{color:#f87171}details{margin:8px 0;border:1px solid #374151;border-radius:8px;"
             "padding:8px 12px;background:#111827}summary{cursor:pointer;font-size:16px;padding:4px 0}</style>")
    return style + head + chart + "<h2>Stocks in each sector (tap to open)</h2>" + blocks + movers + \
        "<p><i>Educational use only. Not investment advice.</i></p>"



# ---------------------------------------------------------- global markets
GLOBAL = {
    "India": [("Nifty 50", "^NSEI"), ("Bank Nifty", "^NSEBANK"), ("Sensex", "^BSESN"), ("India VIX", "^INDIAVIX")],
    "US": [("S&P 500", "^GSPC"), ("Nasdaq", "^IXIC"), ("Dow Jones", "^DJI"),
           ("S&P 500 futures", "ES=F"), ("Nasdaq futures", "NQ=F"), ("Dow futures", "YM=F")],
    "Asia-Pacific": [("Nikkei 225", "^N225"), ("Hang Seng", "^HSI"), ("Shanghai", "000001.SS"),
                     ("KOSPI", "^KS11"), ("Taiwan", "^TWII"), ("Straits Times", "^STI"), ("ASX 200", "^AXJO")],
    "Europe": [("FTSE 100", "^FTSE"), ("DAX", "^GDAXI"), ("CAC 40", "^FCHI")],
    "Commodities, currency, yields": [("Brent crude", "BZ=F"), ("WTI crude", "CL=F"), ("Gold", "GC=F"),
                                      ("USD/INR", "INR=X"), ("Dollar index", "DX-Y.NYB"), ("US 10Y yield", "^TNX")],
}
CUE_SYMBOLS = ["ES=F", "NQ=F", "^N225", "^HSI", "^KS11", "^AXJO"]
_global_cache = {}


def global_data():
    import concurrent.futures as cf
    items = [(g, n, s) for g, lst in GLOBAL.items() for n, s in lst]

    def one(it):
        try:
            return it, load(it[2], "1d", "3mo")
        except Exception:
            return it, None
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(one, items))
    rows = []
    for (g, n, s), d in res:
        if d is None or len(d) < 3:
            continue
        rows.append(dict(group=g, name=n, symbol=s, last=float(d.Close.iloc[-1]),
                         asof=str(d.index[-1])[:10], **_changes(d.Close.values)))
    return pd.DataFrame(rows) if rows else None


def global_data_cached(ttl=300):
    now = time.time()
    if "v" in _global_cache and now - _global_cache["t"] < ttl:
        return _global_cache["v"]
    v = global_data()
    if v is not None:
        _global_cache.update(t=now, v=v)
    return v


def gift_outlook(nifty_close, gift, gift_prev):
    """Expected Nifty opening gap from GIFT Nifty. Uses GIFT's own change when its previous close is known."""
    if not gift or not nifty_close:
        return None
    if gift_prev:
        delta, basis = gift - gift_prev, "GIFT Nifty change vs its own previous close"
    else:
        delta, basis = gift - nifty_close, "GIFT Nifty vs Nifty spot close (includes the futures premium, so it can overstate the gap)"
    lab = "Gap-up open likely" if delta > 50 else "Gap-down open likely" if delta < -50 else "Flat open likely"
    return dict(delta=delta, pct=delta / nifty_close * 100, label=lab, basis=basis, expected=nifty_close + delta)


def global_html(df, gift=0.0, gift_prev=0.0):
    cls = lambda v: "pos" if v >= 0 else "neg"
    fmtp = lambda v: "-" if v != v else f"<span class='{cls(v)}'>{v:+.2f}%</span>"
    cue = df[df.symbol.isin(CUE_SYMBOLS)]
    parts = []
    if len(cue):
        m = float(cue.d1.mean())
        lab = ("Positive" if m > 0.5 else "Mildly positive" if m > 0.15 else
               "Negative" if m < -0.5 else "Mildly negative" if m < -0.15 else "Flat / mixed")
        parts.append(f"<div class='big'>Global cue: {lab} <span class='{cls(m)}'>({m:+.2f}% average)</span></div>"
                     f"<div style='color:#9ca3af'>Average 1-day move of US futures, Nikkei, Hang Seng, KOSPI and ASX 200 "
                     f"({len(cue)} of {len(CUE_SYMBOLS)} available). Indices from closed markets show their last session.</div>")
    nrow = df[df.symbol == "^NSEI"]
    nclose = float(nrow["last"].iloc[0]) if len(nrow) else 0.0
    go_ = gift_outlook(nclose, gift, gift_prev)
    if go_:
        parts.append(f"<h2>GIFT Nifty</h2><div class='big'>{go_['label']}: <span class='{cls(go_['delta'])}'>"
                     f"{go_['delta']:+,.1f} points ({go_['pct']:+.2f}%)</span></div>"
                     f"<div>Latest Nifty close {nclose:,.2f}. Indicative open about <b>{go_['expected']:,.0f}</b>.</div>"
                     f"<div style='color:#9ca3af'>Basis: {go_['basis']}. GIFT Nifty level entered: {gift:,.2f}"
                     f"{f', previous close {gift_prev:,.2f}' if gift_prev else ''}. Rule of thumb: more than 50 points is a gap.</div>")
    else:
        parts.append("<h2>GIFT Nifty</h2><div style='color:#9ca3af'>Enter the GIFT Nifty level (and its previous close) "
                     "from your broker app in the box at the top to see the expected opening gap. "
                     "The level is also drawn on the Nifty 50 chart.</div>")
    for g in GLOBAL:
        sub = df[df.group == g]
        if sub.empty:
            continue
        rows = "".join(f"<tr><td>{r['name']}</td><td>{r['last']:,.2f}</td><td>{fmtp(r['d1'])}</td>"
                       f"<td>{fmtp(r['w1'])}</td><td>{fmtp(r['m1'])}</td><td>{r['asof']}</td></tr>" for _, r in sub.iterrows())
        parts.append(f"<h3>{g}</h3><table><tr><th>Market</th><th>Level</th><th>1 Day</th><th>1 Week</th><th>1 Month</th>"
                     f"<th>Session</th></tr>{rows}</table>")
    style = "<style>.pos{color:#4ade80}.neg{color:#f87171}</style>"
    return style + "".join(parts) + "<p><i>Data from Yahoo Finance, may be delayed. Educational use only.</i></p>"



# ------------------------------------------------------- long / short entry-exit signals
SENS = {"sensitive": 3, "normal": 4, "strict": 5}
REASON_TEXT = {
    "trend": ("Price above SMA50", "Price below SMA50"),
    "ema": ("EMA9 above EMA21", "EMA9 below EMA21"),
    "macd": ("MACD histogram positive", "MACD histogram negative"),
    "mcross": ("MACD bullish cross", "MACD bearish cross"),
    "rsi": ("RSI oversold (below 35)", "RSI overbought (above 65)"),
    "struct": ("Bullish BOS / CHoCH", "Bearish BOS / CHoCH"),
    "sweep": ("Sell-side liquidity sweep", "Buy-side liquidity sweep"),
}
EXIT_TEXT = {"stop": "Stop-loss hit", "target": "Target reached", "reversal": "Momentum faded (score back to zero)"}
STOP_ATR, RR_TARGET = 1.5, 1.5


def _first(mask):
    return int(mask.argmax()) if mask.size and mask.any() else 10 ** 9


def simulate_trade(arr, score, i, side, stop_atr=STOP_ATR, rr=RR_TARGET, exit_level=0.0):
    """Enter at close of bar i. Exit on stop, target, or the score fading back to zero (stop wins ties)."""
    close, hi, lo, atr = arr
    e, a = close[i], atr[i]
    if not np.isfinite(a) or a <= 0 or i + 1 >= len(close):
        return None
    d = 1 if side == "long" else -1
    risk = stop_atr * a
    stop, tgt = e - d * risk, e + d * rr * risk
    h, l, sc = hi[i + 1:], lo[i + 1:], score[i + 1:]
    js = _first(l <= stop) if d == 1 else _first(h >= stop)
    jt = _first(h >= tgt) if d == 1 else _first(l <= tgt)
    jr = _first(sc <= exit_level) if d == 1 else _first(sc >= -exit_level)
    j = min(js, jt, jr)
    t = dict(side=side, i0=i, p0=float(e), stop=float(stop), tgt=float(tgt), risk=float(risk))
    if j == 10 ** 9:
        t.update(i1=None, p1=float(close[-1]), reason=None, open=True, R=float(d * (close[-1] - e) / risk))
        return t
    k = i + 1 + j
    if j == js:
        reason, p1 = "stop", stop
    elif j == jt:
        reason, p1 = "target", tgt
    else:
        reason, p1 = "reversal", close[k]
    t.update(i1=k, p1=float(p1), reason=reason, open=False, R=float(d * (p1 - e) / risk))
    return t


def run_signals(df, score, thresh):
    """Walk through history: enter when the score crosses the threshold while flat, exit by the trade rules."""
    arr = (df.Close.values, df.High.values, df.Low.values, df.ATR.values)
    N, trades, i = len(df), [], 1
    while i < N - 1:
        side = None
        if score[i] >= thresh and score[i - 1] < thresh:
            side = "long"
        elif score[i] <= -thresh and score[i - 1] > -thresh:
            side = "short"
        if side is None:
            i += 1
            continue
        t = simulate_trade(arr, score, i, side)
        if t is None:
            i += 1
            continue
        trades.append(t)
        if t["open"]:
            break
        i = t["i1"] + (0 if t["reason"] == "reversal" else 1)
    return trades


def signal_engine(df, sh, sl, events, n, thresh):
    """Score every bar from past data only, then turn the score into trades. Returns (trades, score, components)."""
    N = len(df)
    close, hi, lo = df.Close.values, df.High.values, df.Low.values
    idx = df.index
    trend = np.where(df.SMA50.isna(), 0, np.where(df.Close > df.SMA50, 1, -1)).astype(float)
    ema = np.where(df.EMA9 > df.EMA21, 1, -1).astype(float)
    mh = np.nan_to_num(df.MACD_H.values)
    macd = np.where(mh > 0, 1, np.where(mh < 0, -1, 0)).astype(float)
    m, sg = df.MACD.values, df.MACD_SIG.values
    mcross = np.zeros(N)
    mcross[1:] = np.where((m[1:] > sg[1:]) & (m[:-1] <= sg[:-1]), 1, np.where((m[1:] < sg[1:]) & (m[:-1] >= sg[:-1]), -1, 0))
    rsi = df.RSI.values
    rs = np.where(np.isnan(rsi), 0, np.where(rsi < 35, 1, np.where(rsi > 65, -1, 0))).astype(float)
    struct = np.zeros(N)
    pos = {t: i for i, t in enumerate(idx)}
    for st_, lv, bt, kind, d in events:
        i = pos.get(bt)
        if i is not None:
            struct[i] += (2 if kind == "CHoCH" else 1) * (1 if d == "bull" else -1)
    ph = {idx.get_loc(t): v for t, v in sh.items()}
    pl = {idx.get_loc(t): v for t, v in sl.items()}
    sweep, last_h, last_l = np.zeros(N), None, None
    for i in range(N):
        p = i - n                                   # a swing is only known n bars after it forms
        if p >= 0:
            if p in ph: last_h = ph[p]
            if p in pl: last_l = pl[p]
        if last_h is not None and hi[i] > last_h and close[i] < last_h: sweep[i] -= 2
        if last_l is not None and lo[i] < last_l and close[i] > last_l: sweep[i] += 2
    comps = dict(trend=trend, ema=ema, macd=macd, mcross=mcross, rsi=rs, struct=struct, sweep=sweep)
    score = sum(comps.values())
    trades = run_signals(df, score, thresh)
    for t in trades:
        sgn = 1 if t["side"] == "long" else -1
        t["score"] = float(score[t["i0"]])
        t["why"] = [REASON_TEXT[k][0 if sgn > 0 else 1] for k, a_ in comps.items() if a_[t["i0"]] * sgn > 0]
    return trades, score, comps


def signal_sections(p, df, sh, sl, liq_up, liq_dn, trades, score):
    """Returns (box shown above the chart, track-record section shown below it)."""
    if score is None:
        return "", ""
    N, T = len(df), SENS[p["signals"]]
    cls = lambda v: "pos" if v >= 0 else "neg"
    cur = float(score[-1])
    last = trades[-1] if trades else None
    if last is not None and last["open"]:
        lg, ago = last["side"] == "long", N - 1 - last["i0"]
        head = ("LONG ENTRY" if lg else "SHORT ENTRY") if ago <= 5 else ("In a LONG trade" if lg else "In a SHORT trade")
        when = "this bar" if ago == 0 else f"{ago} bars ago"
        box = (f"<div class='big'>Signal: <b class='{'pos' if lg else 'neg'}'>{head}</b> "
               f"<span style='font-size:16px'>(entered {when} at {fmt(last['p0'])}, score {last['score']:+.0f})</span></div>"
               f"<div>Why: {', '.join(last['why']) or '-'}</div>"
               f"<div>Stop-loss {fmt(last['stop'])} | Target {fmt(last['tgt'])} | Exit early if the score falls back to zero | "
               f"Open result <span class='{cls(last['R'])}'>{last['R']:+.2f}R</span></div>")
    elif last is not None and (N - 1 - last["i1"]) <= 5:
        lg, ago = last["side"] == "long", N - 1 - last["i1"]
        box = (f"<div class='big'>Signal: <b class='{'pos' if lg else 'neg'}'>{'LONG EXIT' if lg else 'SHORT EXIT'}</b> "
               f"<span style='font-size:16px'>({'this bar' if ago == 0 else f'{ago} bars ago'}: {EXIT_TEXT[last['reason']]})</span></div>"
               f"<div>That trade closed at <span class='{cls(last['R'])}'>{last['R']:+.2f}R</span>. No open position now "
               f"(score {cur:+.0f}; a new entry needs {T:+d} or {-T:+d}).</div>")
    else:
        box = (f"<div class='big'>Signal: <b>Flat, no position</b> (score <span class='{cls(cur)}'>{cur:+.0f}</span>, "
               f"long entry needs {T:+d}, short entry needs {-T:+d})</div>")
    closed = [t for t in trades if not t["open"]]
    if not closed:
        return box, "<h2>Entry / exit signal track record</h2><div>No completed trades yet on this data. Choose a longer period.</div>"
    arr = (df.Close.values, df.High.values, df.Low.values, df.ATR.values)
    sc = np.asarray(score)
    step = max(1, (N - 2) // 400)
    rows, allR = [], []
    for side, name in (("long", "Long"), ("short", "Short")):
        mine = [t for t in closed if t["side"] == side]
        if not mine:
            continue
        rnd = [simulate_trade(arr, sc, i, side) for i in range(60, N - 1, step)]
        rnd = [t["R"] for t in rnd if t is not None and not t["open"]]
        R = [t["R"] for t in mine]
        allR += R
        cnt = lambda r: sum(1 for t in mine if t["reason"] == r)
        rows.append([name, len(mine), f"{sum(1 for x in R if x > 0) / len(R) * 100:.0f}%", f"{np.mean(R):+.2f}R",
                     f"{sum(R):+.1f}R", cnt("target"), cnt("stop"), cnt("reversal"),
                     f"{np.mean(rnd):+.2f}R" if rnd else "-"])
    rows.append(["All trades", len(allR), f"{sum(1 for x in allR if x > 0) / len(allR) * 100:.0f}%", f"{np.mean(allR):+.2f}R",
                 f"{sum(allR):+.1f}R", sum(1 for t in closed if t["reason"] == "target"),
                 sum(1 for t in closed if t["reason"] == "stop"), sum(1 for t in closed if t["reason"] == "reversal"), ""])
    avg = float(np.mean(allR))
    verdict = ("Too few trades to judge (under 20). Treat the markers as ideas only." if len(allR) < 20 else
               "Positive on this chart's past data, but past results do not guarantee future ones." if avg > 0.05 else
               "No clear edge on this chart's past data. Be careful acting on these signals alone.")
    html = (f"<h2>Entry / exit signal track record</h2>"
            f"<div>Each past signal is replayed as a trade: enter at the signal candle's close; stop {STOP_ATR} x ATR away; "
            f"target {RR_TARGET} x that risk; or exit early when the score fades back to zero. A stop and target in the same "
            f"candle counts as a stop. R = one unit of risk. Costs, slippage and gaps are not included.</div>"
            f"{table(rows, ['Side', 'Trades', 'Win rate', 'Average', 'Total', 'Target exits', 'Stop exits', 'Fade exits', 'Random entries, average'])}"
            f"<div><b>{verdict}</b> The open trade, if any, is not counted.</div>")
    return box, html



# ---------------------------------------------------------- commodities (India)
# Yahoo Finance has no MCX feed, so global benchmark futures are converted to Indian units using USD/INR.
COMMODITIES = [
    ("Gold", "GC=F", "per 10 g", lambda c, fx: c * fx / 31.1035 * 10),
    ("Silver", "SI=F", "per kg", lambda c, fx: c * fx / 31.1035 * 1000),
    ("Crude oil (WTI)", "CL=F", "per barrel", lambda c, fx: c * fx),
    ("Brent crude", "BZ=F", "per barrel", lambda c, fx: c * fx),
    ("Natural gas", "NG=F", "per mmBtu", lambda c, fx: c * fx),
    ("Copper", "HG=F", "per kg", lambda c, fx: c * fx / 0.45359237),
    ("Aluminium", "ALI=F", "per kg", lambda c, fx: c * fx / 1000),
]
INDIAN_COMMODITY_ETFS = [("Gold ETF (GOLDBEES)", "GOLDBEES.NS"), ("Silver ETF (SILVERBEES)", "SILVERBEES.NS")]
COMMODITY_PICKS = {"Gold ETF (GOLDBEES)": "GOLDBEES.NS", "Silver ETF (SILVERBEES)": "SILVERBEES.NS",
                   "Gold futures (USD)": "GC=F", "Silver futures (USD)": "SI=F", "Crude oil WTI (USD)": "CL=F",
                   "Brent crude (USD)": "BZ=F", "Natural gas (USD)": "NG=F", "Copper (USD)": "HG=F"}
_comm_cache = {}


def commodity_data():
    import concurrent.futures as cf
    items = [("fx", "USD/INR", "INR=X")] + [("com", n, sy) for n, sy, _, _ in COMMODITIES] + \
            [("etf", n, sy) for n, sy in INDIAN_COMMODITY_ETFS]

    def one(it):
        try:
            return it, load(it[2], "1d", "3mo")
        except Exception:
            return it, pd.DataFrame()
    with cf.ThreadPoolExecutor(max_workers=5) as ex:
        res = {it[2]: d for it, d in ex.map(one, items)}
    fx = res.get("INR=X", pd.DataFrame())
    rows = []
    if len(fx) > 3:
        ch = _changes(fx.Close.values)
        rows.append(dict(kind="fx", name="USD/INR", unit="rupees per US$", last=float(fx.Close.iloc[-1]),
                         asof=str(fx.index[-1])[:10], usd=None, **ch))
    for name, sym, unit, f in COMMODITIES:
        d = res.get(sym, pd.DataFrame())
        if len(d) < 3:
            continue
        if len(fx) > 3:
            m = pd.merge_asof(d[["Close"]].sort_index(), fx[["Close"]].rename(columns={"Close": "fx"}).sort_index(),
                              left_index=True, right_index=True, direction="backward")
            m["fx"] = m["fx"].bfill()
            inr = np.asarray(f(m["Close"].values, m["fx"].values), float)
            rows.append(dict(kind="com", name=name, unit=unit, last=float(inr[-1]), asof=str(d.index[-1])[:10],
                             usd=float(d.Close.iloc[-1]), symbol=sym, **_changes(inr)))
        else:
            rows.append(dict(kind="com", name=name, unit="USD (USD/INR unavailable)", last=float(d.Close.iloc[-1]),
                             asof=str(d.index[-1])[:10], usd=float(d.Close.iloc[-1]), symbol=sym, **_changes(d.Close.values)))
    for name, sym in INDIAN_COMMODITY_ETFS:
        d = res.get(sym, pd.DataFrame())
        if len(d) >= 3:
            rows.append(dict(kind="etf", name=name, unit="per unit, NSE", last=float(d.Close.iloc[-1]),
                             asof=str(d.index[-1])[:10], usd=None, symbol=sym, **_changes(d.Close.values)))
    return pd.DataFrame(rows) if rows else None


def commodity_data_cached(ttl=300):
    now = time.time()
    if "v" in _comm_cache and now - _comm_cache["t"] < ttl:
        return _comm_cache["v"]
    v = commodity_data()
    if v is not None:
        _comm_cache.update(t=now, v=v)
    return v


def commodity_html(df):
    cls = lambda v: "pos" if v >= 0 else "neg"
    fp = lambda v: "-" if v != v else f"<span class='{cls(v)}'>{v:+.2f}%</span>"
    parts = []
    fx = df[df.kind == "fx"]
    if len(fx):
        r = fx.iloc[0]
        parts.append(f"<div class='big'>USD/INR {r['last']:.2f} {fp(r['d1'])}</div>"
                     f"<div style='color:#9ca3af'>A rising dollar-rupee lifts rupee prices of gold, silver and crude "
                     f"even when global prices are flat.</div>")
    com = df[df.kind == "com"]
    if len(com):
        best, worst = com.sort_values("d1").iloc[-1], com.sort_values("d1").iloc[0]
        parts.append(f"<div>Today: strongest <b>{best['name']}</b> {fp(best['d1'])} | weakest <b>{worst['name']}</b> {fp(worst['d1'])}</div>")
        rows = "".join(f"<tr><td>{r['name']}</td><td>{r['last']:,.2f}</td><td>{r['unit']}</td><td>{fp(r['d1'])}</td>"
                       f"<td>{fp(r['w1'])}</td><td>{fp(r['m1'])}</td><td>{r['asof']}</td></tr>" for _, r in com.iterrows())
        parts.append("<h3>Commodities in Indian units (indicative)</h3><table><tr><th>Commodity</th><th>Price in rupees</th>"
                     f"<th>Unit</th><th>1 Day</th><th>1 Week</th><th>1 Month</th><th>Session</th></tr>{rows}</table>")
    etf = df[df.kind == "etf"]
    if len(etf):
        rows = "".join(f"<tr><td>{r['name']}</td><td>{r['last']:,.2f}</td><td>{fp(r['d1'])}</td><td>{fp(r['w1'])}</td>"
                       f"<td>{fp(r['m1'])}</td><td>{r['asof']}</td></tr>" for _, r in etf.iterrows())
        parts.append("<h3>Indian-listed gold and silver (NSE)</h3><table><tr><th>ETF</th><th>Price</th><th>1 Day</th>"
                     f"<th>1 Week</th><th>1 Month</th><th>Session</th></tr>{rows}</table>")
    if not parts:
        return "<p>No commodity data could be loaded.</p>"
    note = ("<p style='color:#9ca3af'>MCX prices are not available on the free data source used here. Rupee prices above are "
            "global futures converted with USD/INR, before import duty, taxes and local premiums, so real MCX prices differ "
            "(for gold and silver they are usually several percent higher). Use them to judge direction and strength, not exact "
            "levels. The NSE gold and silver ETFs track domestic prices. To chart any of these with signals, type its symbol in "
            "the stock box (for example GOLDBEES, SILVERBEES, GC=F, SI=F, CL=F).</p>")
    return "<style>.pos{color:#4ade80}.neg{color:#f87171}</style>" + "".join(parts) + note + \
        "<p><i>Data from Yahoo Finance, may be delayed. Educational use only.</i></p>"


# ----------------------------------------------------------- page + controls
SYMS = [("Nifty 50", "^NSEI"), ("Bank Nifty", "^NSEBANK"), ("Reliance", "RELIANCE.NS"),
        ("TCS", "TCS.NS"), ("HDFC Bank", "HDFCBANK.NS"), ("Infosys", "INFY.NS"), ("SBI", "SBIN.NS")]
INTERVALS = ["1m", "5m", "15m", "30m", "1h", "1d", "1wk"]
_INTRA = [("5d", "5 days"), ("1mo", "1 month"), ("60d", "60 days (max)")]
PERIODS = {
    "1m": [("1d", "1 day"), ("5d", "5 days"), ("7d", "7 days (max)")],
    "5m": _INTRA, "15m": _INTRA, "30m": _INTRA,
    "1h": [("1mo", "1 month"), ("3mo", "3 months"), ("6mo", "6 months"), ("1y", "1 year"), ("2y", "2 years (max)")],
    "1d": [("6mo", "6 months"), ("1y", "1 year"), ("2y", "2 years"), ("5y", "5 years"),
           ("10y", "10 years"), ("max", "All available")],
    "1wk": [("1y", "1 year"), ("5y", "5 years"), ("10y", "10 years"), ("max", "All available")],
}
ALLOWED = {k: [v for v, _ in lst] for k, lst in PERIODS.items()}
DEFAULT_PERIOD = {"1m": "5d", "5m": "5d", "15m": "1mo", "30m": "1mo", "1h": "3mo", "1d": "2y", "1wk": "5y"}
_cache = {}


def cached_load(symbol, interval, period):
    k, now = (symbol, interval, period), time.time()
    if k in _cache and now - _cache[k][0] < 20:
        return _cache[k][1]
    df = load(symbol, interval, period)
    if not df.empty:
        _cache[k] = (now, df)
    return df


def parse_params(q):
    g = lambda k, d: ((q.get(k) or [d])[0] or d).strip()
    symbol = g("symbol", "^NSEI").upper()
    if not any(ch in symbol for ch in ".^=") and not symbol.endswith("-USD"):
        symbol += ".NS"
    interval = g("interval", "15m")
    if interval not in INTERVALS:
        interval = "15m"
    period = g("period", DEFAULT_PERIOD[interval])
    if period not in ALLOWED[interval]:
        period = DEFAULT_PERIOD[interval]

    def num(k, d, lo, hi, cast):
        try:
            return min(max(cast(g(k, str(d))), lo), hi)
        except ValueError:
            return d
    return dict(symbol=symbol, interval=interval, period=period,
                bars=num("bars", 150, 20, 2000, int), detail=g("detail", "clean"),
                view=g("view", "interactive"), refresh=num("refresh", 0, 0, 600, int),
                horizon=num("horizon", 20, 5, 200, int),
                fcast=("off" if g("fcast", "on") == "off" else "on"),
                signals=(g("signals", "normal") if g("signals", "normal") in ("off", "sensitive", "normal", "strict") else "normal"),
                gift=num("gift", 0.0, 0.0, 10000000.0, float), gift_prev=num("gift_prev", 0.0, 0.0, 10000000.0, float),
                capital=num("capital", 100000, 1000, 100000000, int),
                risk=num("risk", 1.0, 0.1, 5.0, float))


CSS = """body{background:#0e1117;color:#e5e7eb;font-family:sans-serif;margin:10px}
table{border-collapse:collapse;margin:6px 0 14px}td,th{border:1px solid #374151;padding:6px 10px;text-align:left}
th{background:#1f2937}h2{margin:18px 0 4px}.big{font-size:22px;margin-bottom:4px}
form{display:flex;flex-wrap:wrap;gap:8px;align-items:flex-end;margin:8px 0}
input,select,button{font-size:16px;padding:8px 10px;background:#1f2937;color:#e5e7eb;border:1px solid #4b5563;border-radius:6px}
button{background:#2563eb;border-color:#2563eb;margin:2px 4px 2px 0}
.chips a{display:inline-block;margin:3px 4px 3px 0;padding:8px 13px;border-radius:16px;background:#1f2937;
color:#e5e7eb;text-decoration:none;border:1px solid #4b5563}.chips a.on{background:#2563eb;border-color:#2563eb}
.chips b{margin-right:6px;color:#9ca3af}
label{font-size:13px;color:#9ca3af;display:flex;flex-direction:column;gap:2px}
.tools{margin:6px 0}"""

NAV_JS = r"""
function banner(t){var b=document.getElementById('bn');
 if(!b){b=document.createElement('div');b.id='bn';
  b.style.cssText='position:fixed;top:0;left:0;right:0;background:#b45309;color:#fff;padding:10px;z-index:9999;text-align:center;font-size:15px';
  document.body.appendChild(b);}
 b.textContent=t;b.style.display=t?'block':'none';}
function sleep(ms){return new Promise(function(r){setTimeout(r,ms);});}
async function alive(){
 for(var i=0;i<8;i++){
  try{var r=await fetch('/ping',{cache:'no-store'});if(r.ok){banner('');return true;}}catch(e){}
  banner('Reconnecting to the analyzer ('+(i+1)+'/8). Keep Pydroid open...');await sleep(1500);}
 banner('Cannot reach the analyzer. Open Pydroid, make sure the script is running, then tap again.');
 return false;}
async function go(url){if(await alive()){banner('Loading...');location.href=url;}}
function nav(a){go(a.getAttribute('href'));return false;}
function goForm(f){go('/?'+new URLSearchParams(new FormData(f)).toString());return false;}
var AUTO=__REFRESH__;
if(AUTO>0){setInterval(async function(){if(!document.hidden&&await alive()){location.reload();}},AUTO*1000);}
"""

CHART_JS = r"""
(function(){
 var gd=document.getElementById('chart');
 if(!gd||!window.Plotly){return;}
 var INIT=__INIT__, FUT=__FUT__, KEY='view:'+__KEY__, busy=false, restored=false, GRID=null, NBARS=0;
 function key(s){return String(s).replace('T',' ').slice(0,19);}
 function ms(s){return Date.parse(key(s).replace(' ','T'));}
 function f2(n){return (n<10?'0':'')+n;}
 function str(m){var d=new Date(m);return d.getFullYear()+'-'+f2(d.getMonth()+1)+'-'+f2(d.getDate())+' '+f2(d.getHours())+':'+f2(d.getMinutes())+':'+f2(d.getSeconds());}
 function traces(){return gd._fullData||gd.data||[];}
 function grid(){
  if(GRID){return GRID;}
  var t=traces().filter(function(q){return q.type==='candlestick';})[0];
  if(!t||!t.x||t.x.length<2){return null;}
  var g=[],i;for(i=0;i<t.x.length;i++){g.push(ms(t.x[i]));}
  NBARS=g.length;for(i=0;i<FUT.length;i++){g.push(ms(FUT[i]));}
  GRID=g;return g;}
 function idxOf(v){var g=GRID,n=g.length,lo=0,hi=n-1;
  if(v<=g[0]){return (v-g[0])/Math.max(g[1]-g[0],1);}
  if(v>=g[n-1]){return (n-1)+(v-g[n-1])/Math.max(g[n-1]-g[n-2],1);}
  while(hi-lo>1){var mid=(lo+hi)>>1;if(g[mid]<=v){lo=mid;}else{hi=mid;}}
  return lo+(v-g[lo])/Math.max(g[lo+1]-g[lo],1);}
 function timeOf(x){var g=GRID,n=g.length;
  if(x<=0){return g[0]+x*Math.max(g[1]-g[0],1);}
  if(x>=n-1){return g[n-1]+(x-(n-1))*Math.max(g[n-1]-g[n-2],1);}
  var i=Math.floor(x);return g[i]+(x-i)*(g[i+1]-g[i]);}
 function xr(){var r=gd._fullLayout.xaxis.range;return [idxOf(ms(r[0])),idxOf(ms(r[1]))];}
 function maxI(){return GRID.length-1;}
 function yFor(lo,hi){
  var box={};
  traces().forEach(function(t){
   if(!t.x||t.name==='RSI'||t.mode==='markers'){return;}
   var ax=t.yaxis||'y',a1,a2;
   if(t.type==='candlestick'){a1=t.low;a2=t.high;}else{a1=t.y;a2=t.y;}
   if(!a1){return;}
   var b=box[ax]=box[ax]||[Infinity,-Infinity];
   for(var i=0;i<t.x.length;i++){
    var k=key(t.x[i]);if(k<lo||k>hi){continue;}
    var a=a1[i],c=a2[i];
    if(a!=null&&isFinite(a)&&a<b[0]){b[0]=a;}
    if(c!=null&&isFinite(c)&&c>b[1]){b[1]=c;}
    if(t.type==='bar'&&b[0]>0){b[0]=0;}
   }});
  var u={};
  Object.keys(box).forEach(function(ax){
   var b=box[ax];if(!isFinite(b[0])||!isFinite(b[1])){return;}
   var span=(b[1]-b[0])||Math.abs(b[1])*0.01||1;
   var low=(b[0]<0||ax==='y'||ax==='y3')?b[0]-span*0.08:0;
   u['yaxis'+ax.slice(1)+'.range']=[low,b[1]+span*0.08];
  });
  return u;}
 function done(){busy=false;}
 function fit(){
  if(!gd._fullLayout){return;}
  var r=gd._fullLayout.xaxis.range,u=yFor(key(r[0]),key(r[1]));
  if(Object.keys(u).length){busy=true;Plotly.relayout(gd,u).then(done,done);}}
 function save(){try{var r=xr();
   localStorage.setItem(KEY,JSON.stringify({span:r[1]-r[0],off:r[1]-(NBARS-1),t:Date.now()}));}catch(e){}}
 function setXY(A,B){var u=yFor(A,B);u['xaxis.range']=[A,B];busy=true;
  Plotly.relayout(gd,u).then(function(){busy=false;save();},done);}
 function setIdx(a,b){if(!grid()){return;}setXY(str(timeOf(a)),str(timeOf(b)));}
 function clampWin(a,b){var M=maxI(),span=Math.min(b-a,M);
  if(a<0){a=0;b=span;}if(b>M){b=M;a=M-span;}if(a<0){a=0;}return [a,b];}
 function restore(){try{var s=JSON.parse(localStorage.getItem(KEY)||'null');
   if(!s||!grid()||Date.now()-s.t>6*3600*1000){return false;}
   var right=(NBARS-1)+s.off,left=right-s.span;
   if(!isFinite(left)||!isFinite(right)||left>=right||right>maxI()){return false;}
   setIdx(left,right);return true;}catch(e){return false;}}
 window.zoomBy=function(f){if(!grid()){return;}var r=xr(),
   span=Math.min(Math.max((r[1]-r[0])*f,10),maxI()),right=Math.min(r[1],maxI());
  var w=clampWin(right-span,right);setIdx(w[0],w[1]);};
 window.panBy=function(d){if(!grid()){return;}var r=xr(),s=(r[1]-r[0])*d,w=clampWin(r[0]+s,r[1]+s);setIdx(w[0],w[1]);};
 window.resetX=function(){try{localStorage.removeItem(KEY);}catch(e){}setXY(INIT[0],INIT[1]);};
 window.allX=function(){if(!grid()){return;}setIdx(0,idxOf(ms(INIT[1])));};
 gd.on&&gd.on('plotly_relayout',function(e){
  if(busy||!e||!grid()){return;}
  for(var k in e){if(k.indexOf('xaxis')===0){
   var r=xr();if(r[0]>maxI()||r[1]<0){window.resetX();return;}
   save();fit();return;}}});
 /* gestures: one finger drags sideways, two fingers pinch; vertical swipes still scroll the page */
 gd.style.touchAction='pan-y';gd.style.userSelect='none';
 var ptr={},G=null,want=null,raf=0,inflight=false;
 function pbox(){var a=gd._fullLayout.xaxis,rc=gd.getBoundingClientRect();return {left:rc.left+a._offset,len:Math.max(a._length,1)};}
 function pts(){return Object.keys(ptr).map(function(k){return ptr[k];});}
 function dist(){var p=pts();return p.length<2?0:Math.hypot(p[0].x-p[1].x,p[0].y-p[1].y);}
 function startG(){
  if(!grid()||!gd._fullLayout){G=null;return;}
  var p=pts(),r=xr(),b=pbox();
  if(p.length===1){G={mode:'pan',x0:p[0].x,r:r,b:b};}
  else if(p.length>=2){var mx=(p[0].x+p[1].x)/2;
   G={mode:'pinch',d0:Math.max(dist(),1),r:r,b:b,f:Math.min(1,Math.max(0,(mx-b.left)/b.len))};}
  else{G=null;}}
 function flush(){raf=0;
  if(!want){return;}
  if(inflight){raf=requestAnimationFrame(flush);return;}
  var w=want;want=null;inflight=true;busy=true;
  var A=str(timeOf(w[0])),B=str(timeOf(w[1])),u=yFor(A,B);u['xaxis.range']=[A,B];
  Plotly.relayout(gd,u).then(function(){inflight=false;},function(){inflight=false;});}
 function queue(a,b){want=clampWin(a,b);if(!raf){raf=requestAnimationFrame(flush);}}
 gd.addEventListener('pointerdown',function(e){ptr[e.pointerId]={x:e.clientX,y:e.clientY};
  try{gd.setPointerCapture(e.pointerId);}catch(x){}startG();});
 gd.addEventListener('pointermove',function(e){
  if(!ptr[e.pointerId]||!G){return;}
  ptr[e.pointerId]={x:e.clientX,y:e.clientY};
  var n=Object.keys(ptr).length,span=G.r[1]-G.r[0];
  if(G.mode==='pan'&&n===1){var sh=-((e.clientX-G.x0)/G.b.len)*span;queue(G.r[0]+sh,G.r[1]+sh);}
  else if(G.mode==='pinch'&&n>=2){
   var ns=Math.min(Math.max(span/(dist()/G.d0),10),maxI()),left=G.r[0]+G.f*span-G.f*ns;queue(left,left+ns);}});
 function endP(e){delete ptr[e.pointerId];
  if(Object.keys(ptr).length===0){G=null;if(want){flush();}
   setTimeout(function(){busy=false;save();fit();},80);}
  else{startG();}}
 gd.addEventListener('pointerup',endP);gd.addEventListener('pointercancel',endP);
 var tries=0;(function again(){
  if(gd._fullLayout&&grid()){if(!restored){restored=true;if(restore()){return;}}fit();}
  if(++tries<6){setTimeout(again,500);}})();
})();
"""


def sel(name, choices, cur, auto=True):
    o = ""
    for c in choices:
        v, lab = (c if isinstance(c, tuple) else (c, c))
        o += f'<option value="{_html.escape(str(v))}"{" selected" if str(v) == str(cur) else ""}>{lab}</option>'
    oc = ' onchange="goForm(this.form)"' if auto else ""
    return f'<select name="{name}"{oc}>{o}</select>'


def controls(p):
    base = {k: p[k] for k in ("symbol", "interval", "period", "bars", "detail", "view", "refresh", "horizon", "signals", "fcast", "gift", "gift_prev", "capital", "risk")}

    def link(**ch):
        d = dict(base); d.update(ch)
        if "interval" in ch and d["period"] not in ALLOWED[d["interval"]]:
            d["period"] = DEFAULT_PERIOD[d["interval"]]
        return "/?" + _html.escape(urlencode(d))

    def chips(items, cur, key):
        return "".join(f'<a class="{"on" if v == cur else ""}" href="{link(**{key: v})}" onclick="return nav(this)">{lab}</a>'
                       for v, lab in items)
    ci = chips([(i, i) for i in INTERVALS], p["interval"], "interval")
    cp = chips(PERIODS[p["interval"]], p["period"], "period")
    cs = chips([(sy, nm) for nm, sy in SYMS], p["symbol"], "symbol")
    return f"""<div class="chips"><a href="/sectors" onclick="return nav(this)">Sector analysis</a>
<a href="/global" onclick="return nav(this)">Global markets</a>
<a href="/commodities" onclick="return nav(this)">Commodities (India)</a></div>
<div class="chips"><b>Candle</b>{ci}</div>
<div class="chips"><b>Period</b>{cp}</div>
<div class="chips"><b>Stock</b>{cs}</div>
<form method="get" action="/" onsubmit="return goForm(this)">
<label>Symbol<input name="symbol" value="{_html.escape(p['symbol'])}" size="12"></label>
<label>Candle{sel('interval', INTERVALS, p['interval'])}</label>
<label>Period{sel('period', PERIODS[p['interval']], p['period'])}</label>
<label>Bars in first view{sel('bars', [40, 80, 150, 300, 500, 1000], p['bars'])}</label>
<label>Detail{sel('detail', [('clean', 'Clean'), ('full', 'Full')], p['detail'])}</label>
<label>Chart{sel('view', [('interactive', 'Interactive'), ('static', 'Static (easy scroll)')], p['view'])}</label>
<label>Auto-refresh{sel('refresh', [(0, 'Off'), (30, '30 s'), (60, '1 min'), (120, '2 min')], p['refresh'])}</label>
<label>Forecast bars{sel('horizon', [10, 20, 50, 100], p['horizon'])}</label>
<label>Forecast candles{sel('fcast', [('on', 'On'), ('off', 'Off')], p['fcast'])}</label>
<label>Entry/Exit signals{sel('signals', [('normal', 'Normal'), ('strict', 'Strict'), ('sensitive', 'Sensitive'), ('off', 'Off')], p['signals'])}</label>
<label>GIFT Nifty<input name="gift" value="{p['gift']:g}" size="8"></label>
<label>GIFT prev close<input name="gift_prev" value="{p['gift_prev']:g}" size="8"></label>
<label>Capital Rs<input name="capital" value="{p['capital']}" size="8"></label>
<label>Risk %{sel('risk', [0.5, 1.0, 2.0], p['risk'])}</label>
<button type="submit">Update</button></form>"""


def page(body, p):
    nav_js = NAV_JS.replace("__REFRESH__", str(int(p["refresh"])))
    return (f'<!doctype html><html><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{_html.escape(p["symbol"])} analysis</title><style>{CSS}</style>'
            f'<script>{nav_js}</script></head><body>'
            f'{body}<p><i>Educational use only. Not investment advice.</i></p></body></html>')


def fmt(v):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.2f}"


def table(rows, header):
    h = "".join(f"<th>{x}</th>" for x in header)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def build_parts(p, swing_n=5):
    """Returns the page in three pieces (or None if there is not enough data)."""
    raw = cached_load(p["symbol"], p["interval"], p["period"])
    if raw.empty or len(raw) < 60:
        return None
    df = add_indicators(raw)
    sh, sl = swing_points(df, swing_n)
    struct = market_structure(df, sh, sl)
    events = structure_events(df, sh, sl, swing_n)
    sigs, sig_score = [], None
    if p["signals"] != "off":
        sigs, sig_score, _ = signal_engine(df, sh, sl, events, swing_n, SENS[p["signals"]])
    obs, fvgs = order_blocks(df), fair_value_gaps(df)
    price = df.Close.iloc[-1]
    liq_up, liq_dn, eqh, eql = liquidity_levels(sh, sl, price)
    bull_p, bear_p, nb, nr = reversal_probability(df, sh, sl)
    bias = bias_score(df, struct)
    plan = trade_plan(df, sh, sl, liq_up, liq_dn, bias >= 0)
    r = df.iloc[-1]
    chg = (price / df.Close.iloc[-2] - 1) * 100
    qty = int((p["capital"] * p["risk"] / 100) / plan["risk"]) if plan["risk"] > 0 else 0

    interactive = p["view"] != "static"
    try:
        mc = monte_carlo(df, plan, liq_up, liq_dn, p["horizon"])
    except Exception:
        mc = None
    fig, init, futs = build_chart(df, sh, sl, obs, fvgs, events, liq_up, liq_dn, plan, p["interval"],
                            p["bars"], p["detail"] != "full", interactive, market_of(p["symbol"]),
                            p["gift"] if p["symbol"] == "^NSEI" else 0.0, sigs, mc, p["fcast"] == "on")
    config = {"displaylogo": False, "doubleClick": False, "scrollZoom": interactive,
              "staticPlot": not interactive, "displayModeBar": False}
    chart = fig.to_html(full_html=False, include_plotlyjs="cdn", config=config, div_id="chart")
    tools = ""
    if interactive:
        tools = ('<div class="tools"><button type="button" onclick="zoomBy(0.6)">＋ Zoom in</button>'
                 '<button type="button" onclick="zoomBy(1.6)">－ Zoom out</button>'
                 '<button type="button" onclick="panBy(-0.4)">◀ Older</button>'
                 '<button type="button" onclick="panBy(0.4)">Newer ▶</button>'
                 '<button type="button" onclick="resetX()">Reset</button>'
                 '<button type="button" onclick="allX()">All data</button></div>')
        chart += "<script>" + CHART_JS.replace("__INIT__", json.dumps(init)).replace("__FUT__", json.dumps(futs)).replace("__KEY__", json.dumps(f"{p['symbol']}|{p['interval']}|{p['period']}|{p['bars']}")) + "</script>"

    plan_rows = [["Entry (last close)", fmt(plan["entry"])], ["Stop-loss", fmt(plan["sl"])],
                 ["Target 1 (1.5R)", fmt(plan["t1"])], ["Target 2 (2.5R)", fmt(plan["t2"])],
                 ["Target 3 (3.5R)", fmt(plan["t3"])], ["Nearest liquidity target", fmt(plan["liq_target"])]]
    zones = []
    for name, z in (("Bullish order block", obs[0]), ("Bearish order block", obs[1]),
                    ("Bullish FVG", fvgs[0]), ("Bearish FVG", fvgs[1])):
        for t, lo, hi in z:
            zones.append([name, str(t)[:16], fmt(lo), fmt(hi)])
    ev_rows = [[kind + (" up" if d == "bull" else " down"), fmt(lv), str(bt)[:16]]
               for st, lv, bt, kind, d in events[-6:]]
    has_vol = df.Volume.sum() > 0
    ind_rows = [["RSI (14)", f"{r.RSI:.1f}"],
                ["SMA 20 / 50 / 200", f"{fmt(r.SMA20)} / {fmt(r.SMA50)} / {fmt(r.SMA200)}"],
                ["EMA 9 / 21", f"{fmt(r.EMA9)} / {fmt(r.EMA21)}"],
                ["MACD / Signal / Hist", f"{r.MACD:.2f} / {r.MACD_SIG:.2f} / {r.MACD_H:.2f}"],
                ["ATR (14)", fmt(r.ATR)],
                ["Relative volume", f"{r.RVOL:.2f}x" if has_vol else "n/a (index has no volume)"]]
    bias_txt = "Bullish" if bias > 1 else "Bearish" if bias < -1 else "Neutral"
    try:
        signal_box, signal_stats_html = signal_sections(p, df, sh, sl, liq_up, liq_dn, sigs, sig_score)
    except Exception as e:
        signal_box, signal_stats_html = "", f"<div>Could not compute signals: {_html.escape(str(e))}</div>"
    try:
        forecast_html = forecast_section(p, df, plan, liq_up, liq_dn, mc)
    except Exception as e:
        forecast_html = f"<h2>Forecast</h2><div>Could not compute the forecast: {_html.escape(str(e))}</div>"
    top = f"""<div class="big"><b>{_html.escape(p['symbol'])}</b> {price:,.2f} ({chg:+.2f}%) | RSI {r.RSI:.0f} | Bias {bias:+d} ({bias_txt})</div>
<div>Last bar: {df.index[-1]} | {p['interval']} candles, {p['period']} ({len(df)} bars loaded) | Yahoo data may be ~15 min delayed | Generated {time.strftime('%H:%M:%S')} | {VERSION}</div>{signal_box}"""
    rest = f"""<h2>Swing plan: {plan['side']}</h2>{table(plan_rows, ['Level', 'Price'])}
<div>Risk per share {fmt(plan['risk'])}. At {p['risk']}% risk on Rs {p['capital']:,}: <b>{qty} shares</b>.</div>
<h2>Reversal scores (heuristic, not a calibrated probability)</h2>
<div>Bullish: <b>{bull_p:.0f}/100</b> &nbsp; Bearish: <b>{bear_p:.0f}/100</b></div>
<ul>{''.join('<li>🟢 ' + n + '</li>' for n in nb)}{''.join('<li>🔴 ' + n + '</li>' for n in nr)}</ul>
{signal_stats_html}
{forecast_html}
<h2>Smart money</h2>
<div>Structure: <b>{struct['trend']}</b> | Latest event: <b>{struct['event']}</b></div>
<h3>Recent BOS / CHoCH</h3>{table(ev_rows, ['Event', 'Level', 'Broken at']) if ev_rows else '<div>None found.</div>'}
<h3>Order blocks and FVGs</h3>{table(zones, ['Zone', 'Candle', 'Low', 'High']) if zones else '<div>No open zones.</div>'}
<div>Buy-side liquidity (above): {', '.join(fmt(x) for x in liq_up) or '-'}</div>
<div>Sell-side liquidity (below): {', '.join(fmt(x) for x in liq_dn) or '-'}</div>
<div>Equal highs: {', '.join(fmt(x) for x in eqh) or '-'} | Equal lows: {', '.join(fmt(x) for x in eql) or '-'}</div>
<h2>Indicators</h2>{table(ind_rows, ['Indicator', 'Value'])}"""
    return dict(top=top, chart=tools + chart, rest=rest,
                chart_h=(900 if has_vol else 820) + 110, rest_rows=len(zones) + len(ev_rows) + 16)


def render(p, swing_n=5):
    form = controls(p)
    parts = build_parts(p, swing_n)
    if parts is None:
        return page(form + "<p>Not enough data. Check the symbol (for example RELIANCE.NS) "
                    "or choose a longer period.</p>", p)
    return page(form + parts["top"] + parts["chart"] + parts["rest"], p)


def embed_page(inner):
    """Minimal dark page used inside Streamlit iframes."""
    return ('<!doctype html><html><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<style>{CSS}</style></head><body>{inner}</body></html>')




def make_handler():
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            try:
                msg = fmt % args
            except Exception:
                msg = str(fmt)
            if "/ping" not in msg:
                print(time.strftime("%H:%M:%S"), msg[:90])

        def _send(self, code, data, ctype="text/html; charset=utf-8"):
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/ping":
                return self._send(200, b"ok", "text/plain")
            if u.path == "/commodities":
                p = parse_params(parse_qs(u.query))
                data = commodity_data_cached()
                inner = commodity_html(data) if data is not None else "<p>Could not load commodity data. Try again in a minute.</p>"
                body = '<div class="chips"><a href="/" onclick="return nav(this)">Back to stock analysis</a></div>' + inner
                return self._send(200, page(body, p).encode("utf-8"))
            if u.path == "/global":
                p = parse_params(parse_qs(u.query))
                data = global_data_cached()
                inner = (global_html(data, p["gift"], p["gift_prev"]) if data is not None
                         else "<p>Could not load global data. Try again in a minute.</p>")
                form = (f'<form method="get" action="/global" onsubmit="return goForm(this)">'
                        f'<label>GIFT Nifty<input name="gift" value="{p["gift"]:g}" size="9"></label>'
                        f'<label>GIFT prev close<input name="gift_prev" value="{p["gift_prev"]:g}" size="9"></label>'
                        f'<button type="submit">Update</button></form>')
                body = '<div class="chips"><a href="/" onclick="return nav(this)">Back to stock analysis</a></div>' + form + inner
                return self._send(200, page(body, p).encode("utf-8"))
            if u.path == "/sectors":
                q = parse_qs(u.query)
                key = (q.get("period") or ["d1"])[0]
                key = key if key in PERIOD_LABEL else "d1"
                chips = "".join(f'<a class="{"on" if k == key else ""}" href="/sectors?period={k}" onclick="return nav(this)">{v}</a>'
                                for k, v in PERIOD_LABEL.items())
                data = sector_data_cached()
                inner = (sector_html(*data, key) if data else "<p>Could not load sector data. Try again in a minute.</p>")
                p = parse_params({})
                body = (f'<div class="chips"><a href="/" onclick="return nav(this)">Back to stock analysis</a> {chips}</div>' + inner)
                return self._send(200, page(body, p).encode("utf-8"))
            if u.path not in ("/", "/index.html", "/report.html"):
                return self._send(404, b"not found", "text/plain")
            p = parse_params(parse_qs(u.query))
            try:
                body = render(p)
            except Exception as e:
                import traceback
                traceback.print_exc()
                body = page(controls(p) + f"<p>Error: {_html.escape(str(e))}</p>", p)
            self._send(200, body.encode("utf-8"))
    return H


if __name__ == "__main__":
    srv, port = None, None
    for port in (8000, 8001, 8080, 8888):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler())
            break
        except OSError:
            continue
    if srv is None:
        print("Could not start the local server (ports busy). Close other runs and try again.")
    else:
        url = f"http://localhost:{port}/"
        print("Indian Stock Analyzer is running.\nOpen Chrome and go to:\n   " + url)
        print("Change stock, candle and period on the page itself.")
        print("Keep this Pydroid screen running (use split screen or pop-up view).")
        print("Press the Stop button in Pydroid to quit.")
        print("Started at", time.strftime("%H:%M:%S"), "- requests will be listed below.")
        try:
            webbrowser.open(url)
        except Exception:
            pass
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
