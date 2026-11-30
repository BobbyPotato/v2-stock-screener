"""Streamlit interface for the AI stock screener."""

from datetime import datetime
import traceback

import pandas as pd
import streamlit as st

from ai_screener import AIScreener
from universe import get_universe


DEFAULT_REQUEST = "Find me 10 travel stocks with strong momentum"
STYLE_OPTIONS = [
    "auto",
    "swing_trading",
    "short_term_momentum",
    "growth_breakout",
    "value_swing",
    "volatility_play",
    "mean_reversion",
    "institutional_interest",
]
EXAMPLE_REQUESTS = [
    "Find me 10 travel stocks with strong momentum",
    "Show me 15 undervalued growth stocks",
    "Give me 8 high volatility stocks for day trading",
    "Find 20 stocks that have pulled back and are due for a bounce",
    "I want quality stocks with high ROE and good momentum",
    "Show me 10 oversold stocks with volume spikes",
]


@st.cache_data(ttl=86400, show_spinner=False)
def load_universe() -> pd.DataFrame:
    """Cache market data for one day rather than re-fetching it on every rerun."""
    return get_universe()


@st.cache_resource
def load_screener() -> AIScreener:
    return AIScreener()


st.set_page_config(page_title="AI Stock Screener", layout="wide")

st.title("AI Stock Screener")
st.caption("Describe your criteria in plain English to find matching stocks.")

with st.sidebar:
    st.header("Examples")
    for index, example in enumerate(EXAMPLE_REQUESTS):
        if st.button(example, key=f"example_{index}", use_container_width=True):
            st.session_state.request_input = example
            st.rerun()

    st.divider()
    show_debug = st.checkbox("Show technical details", value=False)

if "request_input" not in st.session_state:
    st.session_state.request_input = DEFAULT_REQUEST

request = st.text_area(
    "What are you looking for?",
    key="request_input",
    height=100,
    placeholder="For example: Find growth stocks with strong momentum and good fundamentals",
)

settings_col, style_col = st.columns([1, 2])
with settings_col:
    n_results = st.slider("Maximum results", min_value=5, max_value=50, value=50)
with style_col:
    style = st.selectbox(
        "Scoring style",
        STYLE_OPTIONS,
        format_func=lambda value: "Auto (from request)" if value == "auto" else value.replace("_", " ").title(),
    )

scan = st.button("Scan stocks", type="primary", use_container_width=True)
if scan:
    if not request.strip():
        st.session_state.scan_error = "Enter a request before scanning."
        st.session_state.scan_results = None
    else:
        st.session_state.scan_error = None
        st.session_state.scan_traceback = None
        st.session_state.scan_results = None
        try:
            with st.spinner("Loading market data and screening stocks..."):
                universe = load_universe()
                screener = load_screener()
                params = screener.parser.parse(request)
                params["n_stocks"] = min(params.get("n_stocks", 10), n_results)
                if style != "auto":
                    params["style"] = style
                results = screener.screen_parsed(params, universe, verbose=False)

            st.session_state.scan_results = results
            st.session_state.scan_params = params
            st.session_state.scan_request = request
        except Exception as error:
            st.session_state.scan_error = str(error)
            if show_debug:
                st.session_state.scan_traceback = traceback.format_exc()

if st.session_state.get("scan_error"):
    st.error(st.session_state.scan_error)
    if show_debug and st.session_state.get("scan_traceback"):
        with st.expander("Technical details"):
            st.code(st.session_state.scan_traceback)

results = st.session_state.get("scan_results")
if results is not None:
    if results.empty:
        st.warning("No stocks matched your criteria. Try broadening the request or changing the scoring style.")
    else:
        st.subheader(f"Top {len(results)} stocks")
        metric_columns = st.columns(4)
        metric_columns[0].metric("Matches", len(results))
        metric_columns[1].metric("Average score", f"{results['score'].mean():.3f}")

        for column, label in zip(("ret_5d", "ret_10d"), ("Average 5-day return", "Average 10-day return")):
            value = results[column].mean() if column in results.columns else None
            metric_columns[2 if column == "ret_5d" else 3].metric(
                label,
                f"{value:.1%}" if value is not None else "Unavailable",
            )

        if "match" in results.columns:
            relaxed = results[results["match"] != "Exact"]
            if len(relaxed):
                counts = ", ".join(f"{n} {label.lower()}" for label, n in relaxed["match"].value_counts().items())
                st.info(
                    f"Only {len(results) - len(relaxed)} stocks met every criterion, so the list was "
                    f"filled with the next-best candidates ({counts}). See the Match column."
                )

        display_columns = [
            "symbol",
            "match",
            "industry",
            "score",
            "ret_5d",
            "ret_10d",
            "rsi_14",
            "atr_pct",
            "daily_range",
            "volume_spike",
        ]
        available_columns = [column for column in display_columns if column in results.columns]
        st.dataframe(
            results[available_columns],
            use_container_width=True,
            hide_index=True,
        )

        csv_data = results[available_columns].to_csv(index=False)
        st.download_button(
            "Download CSV",
            data=csv_data,
            file_name=f"screener_results_{datetime.now():%Y%m%d_%H%M%S}.csv",
            mime="text/csv",
        )

        with st.expander("Full results"):
            st.dataframe(results, use_container_width=True, hide_index=True)

        params = st.session_state.get("scan_params", {})
        with st.expander("Screening details"):
            st.write(f"Request: {st.session_state.get('scan_request', '')}")
            variables = params.get("variables", [])
            weights = params.get("weights", [])
            st.write(
                "Selected variables: "
                + ", ".join(f"{name} ({weight:.0%})" for name, weight in zip(variables, weights))
            )
            source = params.get("source")
            st.write(
                "Parsed by: "
                + ("local AI (Ollama)" if source == "ollama" else "keyword parser (Ollama unavailable)")
            )
            lower = params.get("lower_is_better", [])
            if lower:
                st.write(f"Lower is better: {', '.join(lower)}")
            themes = params.get("themes", [])
            st.write(f"Sector / industry: {', '.join(t.replace('_', ' ') for t in themes) or 'All'}")
            filters = params.get("filters", {})
            st.write(f"Applied filters: {filters or 'None'}")
            st.write(f"Scoring style: {params.get('style', 'swing_trading').replace('_', ' ').title()}")
