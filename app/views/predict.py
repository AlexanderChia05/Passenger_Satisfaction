from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

import cabin
import report
import ui
from ui import C
from src.whatif import DEFAULT_COSTS, counterfactual

ui.header("Try a passenger",
          "Pick a cabin, describe a passenger and rate their service. Every model then says if they will be "
          "satisfied, next to a simple business rule.")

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

with left:
    st.markdown("#### Start from a real passenger")
    st.caption("Real passengers from the test set. Load one, then change any value below to ask 'what if?'.")
    cols = st.columns(2)
    loaded = ui.loaded_preset()
    for i, name in enumerate(ui.PRESETS):
        cols[i % 2].button(name, on_click=ui.apply_preset, args=(name,), width="stretch", key=f"preset_{i}",
                           type="primary" if name == loaded else "secondary")
    if loaded:
        ex = ui.PRESETS[loaded]
        ui.note(f"<b>{loaded}.</b> {ex['story']} In the survey this passenger said: <b>{ex['actual']}</b>.")
    else:
        ui.note("You have changed the values, so this is no longer a real passenger and there is no real answer to "
                "check against.")

    with st.expander("Passenger and trip", expanded=True):
        a, b = st.columns(2)
        a.selectbox("Gender", C.CATEGORY_VALUES["Gender"], key=ui.key("Gender"))
        b.selectbox("Customer Type", C.CATEGORY_VALUES["Customer Type"], key=ui.key("Customer Type"))
        a.selectbox("Type of Travel", C.CATEGORY_VALUES["Type of Travel"], key=ui.key("Type of Travel"))
        b.number_input("Age", *C.NUM_RANGES["Age"], key=ui.key("Age"))
        a.number_input("Flight Distance (miles)", *C.NUM_RANGES["Flight Distance"], step=50, key=ui.key("Flight Distance"))
        b.number_input("Departure delay (min)", *C.NUM_RANGES["Departure Delay in Minutes"], step=5,
                       key=ui.key("Departure Delay in Minutes"))
        a.number_input("Arrival delay (min)", *C.NUM_RANGES["Arrival Delay in Minutes"], step=5,
                       key=ui.key("Arrival Delay in Minutes"))

    with st.expander("Service ratings  (0 = not applicable)", expanded=True):
        a, b = st.columns(2)
        for i, col in enumerate(C.RATING_COLS):
            (a if i % 2 == 0 else b).select_slider(col, options=[0, 1, 2, 3, 4, 5],
                                                   format_func=ui.rating_label, key=ui.key(col))

with right:
    st.markdown(f'<div style="color:{ui.TEXT2};font-size:.85rem">The verdict, from XGBoost (M4)</div>', unsafe_allow_html=True)
    # The board flips from the previous verdict to the new one (from blank on the first view).
    word = "Satisfied" if good else "Dissatisfied"
    prev_word, prev_good = st.session_state.get("_last_verdict", (None, None))
    st.markdown(ui.flaps(word, good, prev_word, prev_good), unsafe_allow_html=True)
    st.session_state["_last_verdict"] = (word, good)

    probs = ui.predict(X).iloc[0]
    # The verdict is one model's; show at once whether the other member models agree with it.
    others = [m for m in ui.MEMBER_MODELS if m != ui.HEADLINE]
    agree = [m for m in others if (probs[m] >= 0.5) == good]
    differ = [m for m in others if (probs[m] >= 0.5) != good]
    # Each other member's own chance of satisfied; a member agrees when it lands on the same side of 0.5 as XGBoost.
    votes = "".join(
        f'<span class="vote"><span class="nm">{ui.mname(m)}</span>'
        f'<b style="color:{ui.GOOD if probs[m] >= 0.5 else ui.BAD}">{probs[m]:.1%}</b>'
        f'<span class="ag">{"agrees" if m in agree else "disagrees"}</span></span>' for m in others)
    st.markdown(f'<div class="votes-head"><span class="mono" style="color:{ui.TEXT}">{len(agree)} of {len(others)}</span> '
                f'other models agree <span class="muted">· each model\'s chance of satisfied; agree = same side of 50%</span></div>'
                f'<div class="votes">{votes}</div>', unsafe_allow_html=True)
    if differ:
        names = lambda ks: ", ".join(ui.mname(k) for k in ks)  # noqa: E731
        ui.note("<b>The models disagree.</b> {d} {v} {o}, while {a} {v2} {w}. This is a borderline passenger: "
                "check the chart below before acting.".format(
                    d=names(differ), v="says" if len(differ) == 1 else "say",
                    o="dissatisfied" if good else "satisfied", a=names(agree + [ui.HEADLINE]),
                    v2="says" if not agree else "say",
                    w="satisfied" if good else "dissatisfied"), warn=True)
    level = st.select_slider("Confidence level for 'How sure'", [0.80, 0.90, 0.95, 0.99], value=0.95,
                             format_func=lambda v: f"{v:.0%}",
                             help="A conformal prediction set lists the outcomes the model cannot rule out at this "
                                  "level. One outcome left = sure; both left = not sure.")
    cset, certain = ui.conformal_label(p_team, level)
    ood = ui.ood_percentile(X)
    empty_set = cset.startswith("{ }")
    k = st.columns(3)
    k[0].markdown(ui.kpi("Chance of being satisfied", f"{p_team:.1%}", ui.GOOD if good else ui.BAD,
                         "XGBoost's estimate"), unsafe_allow_html=True)
    shown_set = "Unclear" if empty_set else ("Not sure" if not certain else "Sure")
    k[1].markdown(ui.kpi("How sure ({lv:.0%})".format(lv=level), shown_set, ui.TEXT if certain else ui.ACCENT,
                         "only {} is possible".format(cset.strip("{}").lower()) if certain else
                         ("neither answer fits well" if empty_set else "could be either answer")),
                  unsafe_allow_html=True)
    pct = round(ood)
    suffix = "th" if 10 <= pct % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(pct % 10, "th")
    pct_txt = f"{pct}{suffix}"
    k[2].markdown(ui.kpi("How unusual is this passenger", pct_txt,
                         ui.BAD if ood > 99 else (ui.TEXT if ood < 95 else ui.ACCENT),
                         "compared with past passengers (percentile)"), unsafe_allow_html=True)
    if empty_set:
        ui.note(("<b>No clear answer.</b> At {lv:.0%} confidence neither outcome fits well enough. "
                  "A person should check this passenger before acting.").format(lv=level), warn=True)
    elif not certain:
        ui.note(("<b>Not sure.</b> At {lv:.0%} confidence the model cannot rule out either outcome. "
                  "A person should check this passenger before acting.").format(lv=level), warn=True)
    if ood > 99:
        ui.note("<b>Very unusual passenger.</b> This passenger is less like the training data than 99% of past "
                  "passengers, so the predictions may be wrong.", warn=True)
    # Member cards are clickable: the chart below explains whichever member is selected.
    if st.session_state.get("explain_model") not in ui.MEMBER_MODELS:
        st.session_state["explain_model"] = ui.HEADLINE
    shown = st.session_state["explain_model"]
    with st.container(key="model_cards"):
        for m in [ui.HEADLINE] + others:
            with st.container(key=f"mc_{m}"):
                st.markdown(ui.model_card(m, float(probs[m]), selected=m == shown), unsafe_allow_html=True)
                st.button(f"Show what drives {ui.mname(m)}", key=f"explain_{m}",
                          on_click=st.session_state.__setitem__, args=("explain_model", m))
        for m in ui.BASELINES:
            st.markdown(ui.model_card(m, float(probs[m])), unsafe_allow_html=True)

    pos, neg = "Pushes to satisfied", "Pushes to dissatisfied"
    contrib = ui.xgb_contributions(X).head(10)   # the verdict model's drivers also go into the PDF
    if shown == ui.HEADLINE:
        drivers, unit = contrib.copy(), "Contribution (log-odds)"
        method = "SHAP values, computed exactly from the trees"
    else:
        with st.spinner(f"Explaining {ui.mname(shown)}..."):
            drivers = ui.member_contributions(shown, X).head(10).copy()
        unit = "Change in chance of being satisfied (percentage points)"
        method = (f"each input is swapped for the values of {ui.OCCLUSION_BG} typical passengers; "
                  "a bar shows how much the chance of being satisfied falls without this passenger's own value")
    st.markdown(f"#### Why {ui.mname(shown)} decides this way")
    st.markdown(f'<div style="font-size:.8rem;color:{ui.TEXT2};margin:-4px 0 8px">Click a model card to switch '
                f'models · {method}</div>', unsafe_allow_html=True)
    drivers["direction"] = drivers["shap"].map(lambda s: pos if s > 0 else neg)
    chart = alt.Chart(drivers).mark_bar(cornerRadiusEnd=3, height=alt.RelativeBandSize(0.7)).encode(
        x=alt.X("shap:Q", title=unit),
        y=alt.Y("label:N", sort=None, title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=[pos, neg], range=[ui.GOOD, ui.BAD]),
                        legend=None),
        tooltip=["label", alt.Tooltip("shap:Q", format="+.3f" if shown == ui.HEADLINE else "+.1f")],
    ).properties(height=30 * len(drivers))
    st.altair_chart(ui.themed(chart), width="stretch")
    st.markdown(f'<div style="font-size:.8rem;color:{ui.TEXT2};margin-bottom:12px">'
                f'<b style="color:{ui.GOOD}">■</b> {pos} &nbsp;&nbsp; <b style="color:{ui.BAD}">■</b> {neg}</div>',
                unsafe_allow_html=True)

    r1, r2 = st.columns(2)
    # The prepared PDF belongs to one passenger / language / confidence level; never offer a stale one.
    pdf_sig = (tuple(X.iloc[0].tolist()), level)
    if st.session_state.get("pdf_sig") != pdf_sig:
        st.session_state.pop("pdf", None)
    with r1:
        if st.button("Prepare PDF report", width="stretch", key="pdf_btn"):
            try:
                with st.spinner("Finding the cheapest service fixes..."):
                    steps, _ = counterfactual(ui.p_headline, X, DEFAULT_COSTS,
                                              locked=["Gate location", "Departure/Arrival time convenient"], max_steps=6)
                pdf = report.build_pdf(
                    passenger={c: X.iloc[0][c] if isinstance(X.iloc[0][c], str) else X.iloc[0][c] for c in C.FEATURE_COLS},
                    seat=seat, cabin=C.CABIN_NAMES[selected],
                    verdict="Satisfied" if good else "Dissatisfied", good=good, p_team=p_team, conformal=cset,
                    model_rows=[[ui.mname(m), ui.MODEL_INFO[m]["role"], f"{probs[m]:.3f}",
                                 "Satisfied" if probs[m] >= .5 else "Dissatisfied"]
                                for m in ui.MEMBER_MODELS + ui.BASELINES],
                    drivers=[[r.label, f"{r.shap:+.3f}", r.direction] for r in contrib.itertuples()],
                    upgrades=[[i + 1, s, f"{a} -> {b}", c, f"{p0:.3f} -> {p1:.3f}"] for i, (s, a, b, c, p0, p1) in enumerate(steps)],
                    ood_pct=ood)
                st.session_state["pdf"], st.session_state["pdf_sig"] = pdf, pdf_sig
            except Exception as exc:  # reportlab / font / search failure: keep the page usable
                st.error(f"Could not build the PDF report: {type(exc).__name__}: {exc}")
        if "pdf" in st.session_state:
            st.download_button("Download report.pdf", st.session_state["pdf"], "skypulse_passenger_report.pdf",
                               "application/pdf", width="stretch")
    with r2:
        with st.popover("Record what the passenger said", width="stretch"):
            st.caption("Saved to artifacts/feedback.csv. Compare the models → Feedback log shows how often the "
                       "model was right. To retrain on these rows, add them to the training data and re-run "
                       "train_full.py.")
            actual = st.radio("What did the passenger really say?", ["satisfied", "neutral or dissatisfied"])
            if st.button("Save feedback", key="fb_btn"):
                row = {**{c: X.iloc[0][c] for c in C.FEATURE_COLS}, C.TARGET: actual, "p_team": round(p_team, 4),
                       "predicted": "satisfied" if good else "neutral or dissatisfied",
                       "logged_at": datetime.now().isoformat(timespec="seconds")}
                path = C.ARTIFACTS / "feedback.csv"
                try:
                    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
                    st.success("Saved. " + ("The model was right." if row["predicted"] == actual
                                                else "The model was wrong."))
                except OSError as exc:
                    st.error("Could not save feedback: {e}".format(e=exc))
