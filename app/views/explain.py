import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui
from ui import C
from src.features import FEATURE_LABELS

ui.header("Why the model decides",
          "Which answers matter most to XGBoost, how that changes by passenger group, and its logic as simple "
          "IF-THEN rules.")



def simplify_rule(conds: list[str]) -> list[str]:
    """Merge tree-path conditions on the same feature for readability:
    'x ≥ 4 AND x ≤ 4' -> 'x = 4', 'x ≥ 4 AND x ≥ 5' -> 'x ≥ 5' (same logic, shorter)."""
    import re
    lo, hi, order = {}, {}, []
    for c in conds:
        m = re.match(r"^(.*?) (≤|≥) (-?\d+(?:\.\d+)?)$", c)
        if not m:
            order.append(("raw", c))
            continue
        subj, op, txt = m.groups()
        v = (float(txt), txt)
        if subj not in lo and subj not in hi:
            order.append(("feat", subj))
        if op == "≥":
            lo[subj] = max(lo.get(subj, v), v)
        else:
            hi[subj] = min(hi.get(subj, v), v)
    out = []
    for kind, x in order:
        if kind == "raw":
            out.append(x)
        elif x in lo and x in hi and lo[x][0] == hi[x][0]:
            out.append(f"{x} = {lo[x][1]}")
        else:
            out += ([f"{x} ≥ {lo[x][1]}"] if x in lo else []) + ([f"{x} ≤ {hi[x][1]}"] if x in hi else [])
    return out


tab_effect, tab_seg, tab_rules = st.tabs(["What matters most", "By passenger group", "Simple rules"])


@st.cache_data(show_spinner=False)
def model_inputs(raw: pd.DataFrame) -> pd.DataFrame:
    """The 25 engineered inputs XGBoost sees, in readable units (log columns turned back into minutes / miles)."""
    f = ui.load_models()[ui.HEADLINE].named_steps["features"].transform(raw[C.FEATURE_COLS])
    logs = ["log_distance", "log_dep_delay", "log_arr_delay"]
    f[logs] = np.expm1(f[logs])
    return f.rename(columns=lambda c: FEATURE_LABELS.get(c, c))


with tab_effect:
    with st.spinner("Working out SHAP explanations for 6,000 test passengers..."):
        shap_df, raw = ui.test_shap()
    feats = model_inputs(raw)
    glob = shap_df.abs().mean().sort_values(ascending=False)
    takeaway = st.container()  # filled at the end, once the chosen input is known, but shown first
    a, b = st.columns([2, 3], gap="large")
    with a:
        st.markdown("#### Which answers matter most?")
        g = glob.head(15).rename_axis("feature").reset_index(name="impact")
        st.altair_chart(ui.themed(alt.Chart(g).mark_bar(cornerRadiusEnd=3, height=12, color=ui.ACCENT).encode(
            x=alt.X("impact:Q", title="Average push, either way (mean |SHAP|, log-odds)"),
            y=alt.Y("feature:N", sort="-x", title=None),
            tooltip=["feature", alt.Tooltip("impact:Q", format=".3f")]).properties(height=420)), width="stretch")
    with b:
        st.markdown("#### How does one answer change the prediction?")
        f = st.selectbox("Input", glob.index.tolist(), key="effect_feat")
        d = pd.DataFrame({"value": feats[f].to_numpy(), "shap": shap_df[f].to_numpy()})
        enc_y = alt.Y("shap:Q", title="Push towards satisfied (SHAP, log-odds)")
        zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(strokeDash=[4, 4], color=ui.TEXT2).encode(y="z:Q")
        if d["value"].nunique() <= 12:  # flags, class level, ratings, counts: one box per value
            d["value"] = d["value"].round(2)
            ch = alt.Chart(d).mark_boxplot(size=26, color=ui.ACCENT, outliers=False).encode(
                x=alt.X("value:O", title=f, axis=alt.Axis(labelAngle=0)), y=enc_y)
        else:  # continuous: sample of points plus a smoothed trend
            d = d.sample(min(2000, len(d)), random_state=C.SEED)
            pts_ = alt.Chart(d).mark_circle(size=14, opacity=0.35, color=ui.ACCENT).encode(
                x=alt.X("value:Q", title=f), y=enc_y, tooltip=[alt.Tooltip("value:Q", format=",.1f"),
                                                             alt.Tooltip("shap:Q", format="+.3f")])
            ch = pts_ + pts_.transform_loess("value", "shap", bandwidth=0.3).mark_line(color=ui.TEXT, strokeWidth=2)
        st.altair_chart(ui.themed((ch + zero).properties(height=380)), width="stretch")
    # continuous inputs are binned into deciles so the strongest push is a range, not one noisy point
    discrete = d["value"].nunique() <= 12
    key_ = d["value"] if discrete else pd.qcut(d["value"], 10, duplicates="drop").map(
        lambda iv: f"{max(iv.left, 0):,.0f}-{iv.right:,.0f}")
    eff = d.groupby(key_, observed=True)["shap"].mean()
    show = (lambda v: f"{v:g}") if discrete else str
    with takeaway:
        ui.note(f"<b>In short.</b> {glob.index[0]}, {glob.index[1]} and {glob.index[2]} matter most to XGBoost. "
                "SHAP shows how much each answer pushed a passenger towards satisfied (+) or dissatisfied (−). "
                f"For <b>{f}</b>, the biggest push towards satisfied is at {show(eff.idxmax())} ({eff.max():+.2f}); "
                f"towards dissatisfied it is at {show(eff.idxmin())} ({eff.min():+.2f}). Where the chart crosses the "
                "dashed line, this answer switches from pushing one way to the other.")
    st.caption("Right chart: each test passenger's push from this answer, against its value (exact TreeSHAP on "
               "6,000 passengers). The spread at one value comes from answers interacting. For N/A ratings it shows "
               "the filled-in value. "
               "This shows what the model learned, not what causes satisfaction.")

with tab_seg:
    with st.spinner("Working out SHAP explanations for 6,000 test passengers..."):
        shap_df, raw = ui.test_shap()
    seg = raw["Class"].map(lambda c: C.CABIN_NAMES[c]) + " · " + raw["Type of Travel"].astype(str)
    counts = seg.value_counts()
    valid = counts[counts >= 100].index.tolist() or counts.index.tolist()
    a, b, c = st.columns([1, 1, 1])
    s1 = a.selectbox("Group A", valid, index=0)
    s2 = b.selectbox("Group B", valid, index=min(1, len(valid) - 1))
    top_n = c.slider("Answers shown", 5, 20, 10)
    imp = shap_df.abs().groupby(seg).mean()
    diff = (imp.loc[s1] - imp.loc[s2]).sort_values()
    if s1 != s2:  # comparing a segment with itself has no "more important" driver
        ui.note(("<b>In short.</b> <b>{a}</b> matters much more for {s1}; <b>{b}</b> matters more for {s2}. "
                  "So each group needs different service priorities.").format(a=diff.index[-1], s1=s1, b=diff.index[0], s2=s2))
    st.markdown("#### What matters most to each group?")
    order = imp.loc[[s1, s2]].mean().sort_values(ascending=False).head(top_n).index.tolist()
    long = imp.loc[[s1, s2], order].reset_index(names="segment").melt("segment", var_name="feature", value_name="impact")
    bars = alt.Chart(long).mark_bar(cornerRadiusEnd=3, height=10).encode(
        x=alt.X("impact:Q", title="Average push, either way (mean |SHAP|, log-odds)"),
        y=alt.Y("feature:N", sort=order, title=None),
        yOffset="segment:N",
        color=alt.Color("segment:N", scale=alt.Scale(range=[ui.ACCENT, "#5ab0ff"]), legend=ui.bottom_legend()),
        tooltip=["segment", "feature", alt.Tooltip("impact:Q", format=".3f")]).properties(height=30 * top_n)
    st.altair_chart(ui.themed(bars), width="stretch")

    st.markdown("#### What matters most in every group?")
    heat_cols = imp.mean().sort_values(ascending=False).head(12).index.tolist()
    hl = imp.loc[valid, heat_cols].reset_index(names="segment").melt("segment", var_name="feature", value_name="impact")
    heat = alt.Chart(hl).mark_rect(cornerRadius=3).encode(
        x=alt.X("feature:N", sort=heat_cols, title=None, axis=alt.Axis(labelAngle=-35)),
        y=alt.Y("segment:N", title=None),
        color=alt.Color("impact:Q", scale=alt.Scale(range=["#1b212b", "#f0b43c"], interpolate="rgb"),
                        legend=alt.Legend(orient="right", title="Average push", gradientLength=120)),
        tooltip=["segment", "feature", alt.Tooltip("impact:Q", format=".3f")]).properties(height=36 * len(valid))
    st.altair_chart(ui.themed(heat), width="stretch")
    st.caption("Brighter cell = that answer moves the prediction more for that group. SHAP explains the model, not "
               "the world: it shows links, not causes. Related ratings (for example seat, food and cleanliness) "
               "share the credit, so look at groups of answers rather than one alone.")

with tab_rules:
    sur = ui.load_trust()["surrogates"]
    depth = st.select_slider("Rule length (most conditions per rule)", list(sur), value=3)
    s = sur[depth]
    ui.note(f"<b>In short.</b> A small decision tree learns to <b>copy XGBoost</b>, so its logic reads as IF-THEN "
            f"rules. These {s['n_rules']} rules agree with XGBoost on {s['fidelity']*100:.1f}% of test passengers "
            f"(fidelity) and get {s['accuracy']*100:.1f}% right. Longer rules copy XGBoost better but are harder to read.")
    k = st.columns(4)
    k[0].markdown(ui.kpi("Rules", str(s["n_rules"])), unsafe_allow_html=True)
    k[1].markdown(ui.kpi("Agrees with XGBoost", f"{s['fidelity']*100:.1f}%", ui.ACCENT), unsafe_allow_html=True)
    k[2].markdown(ui.kpi("Accuracy (real outcome)", f"{s['accuracy']*100:.1f}%", ui.GOOD), unsafe_allow_html=True)
    k[3].markdown(ui.kpi("Business rule accuracy", f"{ui.load_metrics()['models']['rule']['Accuracy']*100:.1f}%", ui.MUTED),
                  unsafe_allow_html=True)
    html = ui.step_head(("Rule #", "min-width:2.4rem"), ("Condition", "flex:1"), ("Predicts", "width:8.5rem;text-align:center"),
                        ("Confidence", "width:7rem;text-align:right"),
                        ("Passengers covered", "width:9rem;text-align:right"))
    for i, r in s["rules"].iterrows():
        sat = r["prediction"] == "Satisfied"
        color = ui.GOOD if sat else ui.BAD
        conds = " <span style='color:#8b95a3'>and</span> ".join(
            ui.translate_condition(c) for c in simplify_rule(r["rule"].split(" AND ")))
        html += (f'<div class="step"><span class="n">R{i+1:02d}</span><span style="flex:1"><span style="color:#8b95a3">'
                 f'If</span> {conds}</span>'
                 f'<span style="width:8.5rem;text-align:center"><span class="chip {"good" if sat else "bad"}">'
                 f'{"Satisfied" if sat else "Dissatisfied"}</span></span>'
                 f'<span class="mono" style="width:7rem;text-align:right;color:{color}">{r["confidence"]*100:.0f}%</span>'
                 f'<span class="mono" style="width:9rem;text-align:right;color:#8b95a3">{r["support %"]:.1f}%</span></div>')
    # fixed-width columns: scroll inside the box on phones instead of widening the page
    st.markdown(f'<div style="overflow-x:auto">{html}</div>', unsafe_allow_html=True)
