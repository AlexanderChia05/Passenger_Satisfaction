import altair as alt
import pandas as pd
import streamlit as st

import cabin
import ui
from ui import C

ui.header("Showcase", "Pick a passenger, change anything, and see what every model predicts and why.")

# Segmented controls return None when the active option is clicked again; restore the last value.
class_key = ui.key("Class")
if st.session_state.get(class_key) is None:
    st.session_state[class_key] = st.session_state.get("_last_class", "Business")

top = st.container(key="predict_top")
top.segmented_control("Cabin class", C.CLASS_ORDER[::-1], format_func=lambda c: C.CABIN_NAMES[c], key=class_key)

X = ui.current_passenger()
p_team = float(ui.p_headline(X)[0])
good = p_team >= 0.5

# ---- 3D cabin ----
selected = st.session_state[class_key]
row = X.iloc[0]
seat = cabin.pick_seat(selected, f"{row['Gender']}{row['Age']}{row['Customer Type']}{row['Flight Distance']}")
cabin.render(selected, seat, good, p_team, ui.cabin_rates())
st.session_state["_last_class"] = selected

left, right = st.container(key="predict_main").columns([5, 7], gap="large")

# ---------------- input ----------------
with left:
    st.markdown("#### Passenger")
    loaded = ui.loaded_preset()
    st.session_state["preset_pick"] = loaded  # None once a value is edited, so the box shows the placeholder
    st.selectbox("Example passenger", list(ui.PRESETS), index=None, key="preset_pick",
                 placeholder="Edited passenger",
                 on_change=lambda: st.session_state["preset_pick"] and ui.apply_preset(st.session_state["preset_pick"]))
    if loaded:
        ex = ui.PRESETS[loaded]
        st.caption(f"{ex['story']} Real answer in the survey: **{ex['actual']}**.")
    else:
        st.caption("Values changed, so there is no real answer to check against. Pick an example to reset.")

    # Ratings are grouped by when in the journey the passenger meets each service.
    trip_tab, rating_tab = st.tabs(["Trip", "Service ratings"])
    with trip_tab:
        a, b = st.columns(2)
        a.selectbox("Gender", C.CATEGORY_VALUES["Gender"], key=ui.key("Gender"))
        b.number_input("Age", *C.NUM_RANGES["Age"], key=ui.key("Age"))
        a.selectbox("Customer type", C.CATEGORY_VALUES["Customer Type"], key=ui.key("Customer Type"))
        b.selectbox("Type of travel", C.CATEGORY_VALUES["Type of Travel"], key=ui.key("Type of Travel"))
        a.number_input("Distance (miles)", *C.NUM_RANGES["Flight Distance"], step=50, key=ui.key("Flight Distance"))
        b.number_input("Departure delay (min)", *C.NUM_RANGES["Departure Delay in Minutes"], step=5,
                       key=ui.key("Departure Delay in Minutes"))
        a.number_input("Arrival delay (min)", *C.NUM_RANGES["Arrival Delay in Minutes"], step=5,
                       key=ui.key("Arrival Delay in Minutes"))
    with rating_tab:
        st.caption("0 = not rated")
        for stage, info in C.STAGES.items():
            st.markdown(f"**{stage}**")
            cols = st.columns(2)
            for i, col in enumerate(info["ratings"]):
                cols[i % 2].select_slider(col, options=[0, 1, 2, 3, 4, 5], format_func=ui.rating_label,
                                          key=ui.key(col))

# ---------------- output ----------------
with right:
    st.markdown(f"#### Prediction · {ui.mname(ui.HEADLINE)}")
    # The board flips from the previous verdict to the new one (from blank on the first view).
    word = "Satisfied" if good else "Dissatisfied"
    prev_word, prev_good = st.session_state.get("_last_verdict", (None, None))
    st.markdown(ui.flaps(word, good, prev_word, prev_good), unsafe_allow_html=True)
    st.session_state["_last_verdict"] = (word, good)

    probs = ui.predict(X).iloc[0]
    others = [m for m in ui.MEMBER_MODELS if m != ui.HEADLINE]
    agree = [m for m in others if (probs[m] >= 0.5) == good]
    level = 0.95
    cset, certain = ui.conformal_label(p_team, level)
    k = st.columns(3)
    k[0].markdown(ui.kpi("Chance satisfied", f"{p_team:.1%}", ui.GOOD if good else ui.BAD), unsafe_allow_html=True)
    k[1].markdown(ui.kpi("Confidence", "Sure" if certain else "Not sure", ui.TEXT if certain else ui.ACCENT,
                         f"at {level:.0%}, conformal check"), unsafe_allow_html=True)
    k[2].markdown(ui.kpi("Other models agree", f"{len(agree)} of {len(others)}",
                         ui.TEXT if len(agree) == len(others) else ui.ACCENT), unsafe_allow_html=True)

    # Warnings only when something needs a person to look.
    if not certain:
        ui.note(f"<b>Not sure.</b> At {level:.0%} confidence the model cannot rule out either answer. "
                "A person should check this passenger.", warn=True)
    elif len(agree) < len(others):
        ui.note("<b>The models disagree.</b> A borderline passenger: compare the models below before acting.", warn=True)
    if ui.ood_percentile(X) > 99:
        ui.note("<b>Very unusual passenger.</b> Less like the training data than 99% of past passengers, so the "
                "predictions may be wrong.", warn=True)

    table = pd.DataFrame([{"Model": ui.mname(m), "Chance satisfied": float(probs[m]),
                           "Says": "Satisfied" if probs[m] >= 0.5 else "Dissatisfied"}
                          for m in [ui.HEADLINE] + others + ui.BASELINES])
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Chance satisfied": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent")})

    st.markdown("#### Why")
    if st.session_state.get("explain_model") not in ui.MEMBER_MODELS:
        st.session_state["explain_model"] = ui.HEADLINE
    shown = st.segmented_control("Explain model", [ui.HEADLINE] + others, format_func=ui.mname, required=True,
                                 key="explain_model", label_visibility="collapsed")
    pos, neg = "Pushes to satisfied", "Pushes to dissatisfied"
    if shown == ui.HEADLINE:
        drivers, unit = ui.xgb_contributions(X).head(8).copy(), "Contribution (SHAP, log-odds)"
    else:
        with st.spinner(f"Explaining {ui.mname(shown)}..."):
            drivers = ui.member_contributions(shown, X).head(8).copy()
        unit = "Change in chance satisfied (pts)"
    drivers["direction"] = drivers["shap"].map(lambda s: pos if s > 0 else neg)
    chart = alt.Chart(drivers).mark_bar(cornerRadiusEnd=3, height=alt.RelativeBandSize(0.7)).encode(
        x=alt.X("shap:Q", title=unit),
        y=alt.Y("label:N", sort=None, title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=[pos, neg], range=[ui.GOOD, ui.BAD]),
                        legend=ui.bottom_legend()),
        tooltip=["label", alt.Tooltip("shap:Q", format="+.3f" if shown == ui.HEADLINE else "+.1f")],
    ).properties(height=28 * len(drivers))
    st.altair_chart(ui.themed(chart), width="stretch")
