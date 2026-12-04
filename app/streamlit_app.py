"""SkyPulse - airline passenger satisfaction system.

Run from the project root:  streamlit run app/streamlit_app.py
"""
import streamlit as st

st.set_page_config(page_title="SkyPulse · Passenger Satisfaction", page_icon="✈", layout="wide")

import ui  # noqa: E402

# Streamlit drops widget state for widgets not on the current page; re-assigning
# the passenger keys keeps the same passenger across pages.
for k in [k for k in st.session_state if str(k).startswith("p_")]:
    st.session_state[k] = st.session_state[k]

ui.setup_page()
ui.init_passenger()
# First visit after a server start loads ~all models from disk; show progress instead of a blank page.
with st.spinner("Loading the trained models..."):
    ui.load_models()
    ui.load_variants()
    ui.load_trust()
    ui.load_test_predictions()

m = ui.load_metrics()
full = m.get("mode") == "full"

# Pages follow the order of the work: the problem, the data, building and comparing models, explaining them,
# then using the chosen model. The Overview page maps every checklist step to the page that shows it.
pages = {
    "Start": [
        st.Page("views/overview.py", title="Overview", icon=":material/map:", default=True),
    ],
    "1 · Data": [
        st.Page("views/data.py", title="The data", icon=":material/table_view:"),
    ],
    "2 · Models": [
        st.Page("views/results.py", title="How the models were built", icon=":material/science:"),
        st.Page("views/compare.py", title="Compare the models", icon=":material/compare_arrows:"),
    ],
    "3 · Explain": [
        st.Page("views/explain.py", title="Why the model decides", icon=":material/insights:"),
    ],
    "4 · Use": [
        st.Page("views/predict.py", title="Try a passenger", icon=":material/flight:"),
        st.Page("views/policy.py", title="Who gets a voucher", icon=":material/rule:"),
    ],
}
try:
    st.navigation(pages).run()
except Exception as exc:  # st.stop / st.rerun are BaseException subclasses, so they still pass through
    st.error(f"Something went wrong on this page: {type(exc).__name__}: {exc}. "
             "The other pages still work. The details below help us fix it.")
    with st.expander("Technical details"):
        st.exception(exc)

with st.sidebar:
    st.markdown('<div class="brand"><div class="name">SkyPulse</div><div class="meta">BMDS2114 · {mode}<br>'
                '{n:,} to learn from · {t:,} to test</div></div>'.format(
                    mode="tuned models" if full else "prototype models", n=m["trained_on_rows"], t=m["test_rows"]),
                unsafe_allow_html=True)
    if not full:
        st.caption("Run `python train_full.py` for the full system.")
    # Pickled models are only guaranteed to behave identically with the library versions that saved them.
    from src.store import environment_mismatches
    for msg in environment_mismatches(ui.ART):
        st.warning(f"Version mismatch: {msg}. Run `pip install -r requirements.txt`.")
