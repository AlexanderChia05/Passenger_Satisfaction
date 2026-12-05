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

# Five pages, switched by a segmented bar at the top left (no sidebar). Native routing still runs only the
# selected page; the bar just calls st.switch_page.
pages = [
    st.Page("views/predict.py", title="Showcase", icon=":material/flight:", default=True),
    st.Page("views/how_it_works.py", title="How It Works", icon=":material/map:"),
    st.Page("views/results.py", title="Model Building", icon=":material/science:"),
    st.Page("views/compare.py", title="Model Comparison", icon=":material/compare_arrows:"),
    st.Page("views/explain.py", title="Why It Decides", icon=":material/insights:"),
]
current = st.navigation(pages, position="hidden")
by_title = {page.title: page for page in pages}


def _switch_page():
    target = by_title[st.session_state["nav_page"]]
    if target is not current:
        st.switch_page(target)


st.session_state["nav_page"] = current.title
st.segmented_control("Pages", list(by_title), key="nav_page", required=True, label_visibility="collapsed",
                     format_func=lambda t: f"{by_title[t].icon} {t}", on_change=_switch_page)
if not full:
    st.caption("Run `python train_full.py` for the full system.")
# Pickled models are only guaranteed to behave identically with the library versions that saved them.
from src.store import environment_mismatches  # noqa: E402
for msg in environment_mismatches(ui.ART):
    st.warning(f"Version mismatch: {msg}. Run `pip install -r requirements.txt`.")

try:
    current.run()
except Exception as exc:  # st.stop / st.rerun are BaseException subclasses, so they still pass through
    st.error(f"Something went wrong on this page: {type(exc).__name__}: {exc}. "
             "The other pages still work. The details below help us fix it.")
    with st.expander("Technical details"):
        st.exception(exc)
