"""
Indian Stock Analyzer - Streamlit Cloud front end.
Uses analyzer.py for all the analysis (RSI, MACD, MAs, volume, SMC, liquidity,
swing stop-loss/targets, reversal score). Educational use only.
"""
import streamlit as st
import streamlit.components.v1 as components

import analyzer as A

st.set_page_config(page_title="Indian Stock Analyzer", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("<style>.block-container{padding-top:1.2rem}</style>", unsafe_allow_html=True)
st.title("Indian Stock Analyzer")

section = st.radio("Section", ["Stock analysis", "Sector analysis", "Global markets", "Commodities (India)"], horizontal=True,
                   label_visibility="collapsed")

with st.expander("GIFT Nifty level (optional, type it from your broker app)"):
    g1, g2 = st.columns(2)
    gift = g1.number_input("GIFT Nifty now", min_value=0.0, value=0.0, step=1.0, format="%.2f")
    gift_prev = g2.number_input("GIFT Nifty previous close", min_value=0.0, value=0.0, step=1.0, format="%.2f")
    st.caption("Shown as a key level on the Nifty 50 chart and used for the expected opening gap in Global markets.")

if section == "Commodities (India)":
    if st.button("Refresh data"):
        A._comm_cache.clear()
    with st.spinner("Loading commodity prices (10-20 seconds the first time)..."):
        cdata = A.commodity_data_cached()
    if cdata is None:
        st.error("Could not load commodity data right now. Wait a minute and press Refresh data.")
    else:
        components.html(A.embed_page(A.commodity_html(cdata)), height=1100, scrolling=True)
    st.stop()

if section == "Global markets":
    if st.button("Refresh data"):
        A._global_cache.clear()
    with st.spinner("Loading global markets (10-20 seconds the first time)..."):
        gdata = A.global_data_cached()
    if gdata is None:
        st.error("Could not load global data right now. Wait a minute and press Refresh data.")
    else:
        components.html(A.embed_page(A.global_html(gdata, gift, gift_prev)), height=1700, scrolling=True)
    st.stop()
if section == "Sector analysis":
    c1, c2 = st.columns([4, 1])
    with c1:
        per = st.radio("Period", list(A.PERIOD_LABEL), format_func=A.PERIOD_LABEL.get, horizontal=True)
    with c2:
        if st.button("Refresh data"):
            A._sector_cache.clear()
    with st.spinner("Loading sector data (about 10-20 seconds the first time)..."):
        data = A.sector_data_cached()
    if data is None:
        st.error("Could not load sector data right now. Wait a minute and press Refresh data.")
    else:
        components.html(A.embed_page(A.sector_html(*data, per)), height=1700, scrolling=True)
    st.stop()

# ---------------------------------------------------------------- controls
names = [n for n, _ in A.SYMS]
pick = st.radio("Stock", names, horizontal=True)
commodity = st.selectbox("Or pick a commodity / gold-silver ETF", ["-"] + list(A.COMMODITY_PICKS))
custom = st.text_input("Or type any symbol here (e.g. TATAMOTORS, ZOMATO.NS, ^GSPC, GC=F) and press Enter",
                       value="", placeholder="Leave empty to use the buttons above")
symbol = (custom.strip() if custom.strip() else
          A.COMMODITY_PICKS[commodity] if commodity != "-" else dict(A.SYMS)[pick])

interval = st.radio("Candle interval", A.INTERVALS, index=2, horizontal=True)
periods = A.PERIODS[interval]
values = [v for v, _ in periods]
period = st.radio("Time period (longest available history is the last option)", values,
                  index=values.index(A.DEFAULT_PERIOD[interval]),
                  format_func=dict(periods).get, horizontal=True, key=f"period_{interval}")

with st.expander("More settings"):
    m1, m2, m3, m4, m5 = st.columns(5)
    bars = m1.selectbox("Bars in first view", [40, 80, 150, 300, 500, 1000], index=2)
    detail = m2.selectbox("Detail", ["clean", "full"],
                          format_func=lambda v: "Clean" if v == "clean" else "Full")
    view = m3.selectbox("Chart", ["interactive", "static"],
                        format_func=lambda v: "Interactive" if v == "interactive" else "Static")
    signals = m4.selectbox("Entry/Exit signals", ["normal", "strict", "sensitive", "off"],
                           format_func=lambda v: v.capitalize())
    fcast = m5.selectbox("Forecast candles", ["on", "off"], format_func=lambda v: v.capitalize())
    n1, n2, n3, n4 = st.columns(4)
    refresh = n1.selectbox("Auto-refresh", [0, 30, 60, 120],
                           format_func=lambda v: "Off" if v == 0 else f"{v} s")
    horizon = n2.selectbox("Forecast bars ahead", [10, 20, 50, 100], index=1)
    capital = n3.number_input("Capital (Rs)", 1000, 100000000, 100000, step=10000)
    risk = n4.selectbox("Risk per trade (%)", [0.5, 1.0, 2.0], index=1)

q = {"symbol": [symbol], "interval": [interval], "period": [period], "bars": [str(bars)],
     "detail": [detail], "view": [view], "refresh": [str(refresh)],
     "horizon": [str(horizon)], "signals": [signals], "fcast": [fcast], "gift": [str(gift)], "gift_prev": [str(gift_prev)], "capital": [str(capital)], "risk": [str(risk)]}
p = A.parse_params(q)


# ----------------------------------------------------------------- display
@st.fragment(run_every=(p["refresh"] or None))
def show(p):
    with st.spinner("Loading market data..."):
        parts = A.build_parts(p)
    if parts is None:
        st.error("Could not load enough data for this symbol/period. "
                 "Check the symbol, try another period, or wait a minute and retry.")
        if A.LAST_ERR:
            st.caption(f"Data source message: {A.LAST_ERR}")
        return
    components.html(A.embed_page(parts["top"] + parts["chart"]),
                    height=parts["chart_h"], scrolling=False)
    components.html(A.embed_page(parts["rest"]),
                    height=1150 + 34 * parts["rest_rows"], scrolling=True)


show(p)
