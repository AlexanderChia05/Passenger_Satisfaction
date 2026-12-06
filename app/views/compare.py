import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

import error_analysis
import ui
from src.evaluation import metrics_from_proba
from ui import C

meta = ui.load_metrics()
ui.header("Model Comparison",
          "See how each model scores on passengers it never saw, where it goes wrong, and which one to pick."
          + " " + ("Tuned models trained on the full training set." if meta.get("mode") == "full"
                   else "Prototype numbers: untuned models trained on a 20k-row sample."))

m = meta["models"]
preds = ui.load_test_predictions()
y = preds["y_true"].to_numpy()
tab_group, tab_over, tab_err, tab_duel, tab_rob, tab_fair = st.tabs(
    ["Test on a group", "Leaderboard & pick", "Mistakes", "Head to head", "Robustness", "Fairness"])

GROUP_FILTERS = {C.CLASS_COL: "Cabin", "Type of Travel": "Type of travel", "Customer Type": "Customer type"}
DELAY_COLS = ["Departure Delay in Minutes", "Arrival Delay in Minutes"]


@st.cache_data(show_spinner="Scoring the group...", max_entries=16)
def group_scores(keys: tuple, filters: tuple, n: int, hide: int, delay: int) -> tuple[pd.DataFrame, int, float]:
    """Test-set metrics of each model on a filtered sample, clean and under stress.

    Stress: `hide`% of ratings set to 0 (the dataset's "not rated" code) and `delay` extra minutes on both delays.
    Clean scores reuse the saved test-set predictions; stressed ones are predicted live.
    """
    sel = preds
    for col, vals in filters:
        if vals:
            sel = sel[sel[col].astype(str).isin(vals)]
    if sel.empty:
        return pd.DataFrame(), 0, 0.0
    sel = sel.sample(min(n, len(sel)), random_state=C.SEED)
    yy = sel["y_true"].to_numpy()
    X = sel[C.FEATURE_COLS].copy()
    mask = np.random.default_rng(C.SEED).random((len(X), len(C.RATING_COLS))) < hide / 100
    X[C.RATING_COLS] = X[C.RATING_COLS].mask(mask, 0)
    X[DELAY_COLS] = X[DELAY_COLS] + delay
    models = {**ui.load_models(), **ui.load_variants()}
    rows = []
    for k in keys:
        clean = metrics_from_proba(yy, sel[k].to_numpy())
        stressed = metrics_from_proba(yy, models[k].predict_proba(X)[:, 1]) if hide or delay else clean
        rows.append({"key": k, "Model": ui.mname(k), **{m: clean[m] for m in ("Accuracy", "Recall", "F1", "MCC")},
                     "F1 stressed": stressed["F1"], "F1 drop (pts)": (clean["F1"] - stressed["F1"]) * 100})
    return pd.DataFrame(rows), len(sel), float(yy.mean())


with tab_group:
    keys_all = [k for k in ui.MEMBER_MODELS + ["xgb_mono"] + ui.BASELINES if k in preds]
    top = st.columns([3, 1])
    picked = top[0].multiselect("Models", keys_all, default=ui.MEMBER_MODELS, format_func=ui.mname)
    n_pax = top[1].selectbox("Passengers scored", [500, 1000, 2000], index=1)
    fcols = st.columns(3)
    filters = tuple(
        (col, tuple(fc.multiselect(label, sorted(preds[col].astype(str).unique()), placeholder="All",
                                   format_func=lambda v: C.CABIN_NAMES.get(v, v))))
        for fc, (col, label) in zip(fcols, GROUP_FILTERS.items()))
    scols = st.columns(2)
    hide = scols[0].slider("Stress: ratings hidden", 0, 50, 20, step=10, format="%d%%",
                           help="Share of the 14 service ratings blanked out (set to 0, the survey's 'not rated' code)")
    delay = scols[1].slider("Stress: extra delay (min)", 0, 120, 0, step=15,
                            help="Added to both departure and arrival delay")
    sig = (tuple(picked), filters, n_pax, hide, delay)
    if st.button("Run comparison", type="primary", disabled=not picked):
        st.session_state["group_cmp"] = (sig, *group_scores(*sig))

    if "group_cmp" not in st.session_state:
        ui.note("Pick models, a passenger group and how much stress to add, then press <b>Run comparison</b>.")
    else:
        last_sig, res, n_used, share_sat = st.session_state["group_cmp"]
        if last_sig != sig:
            st.caption("You changed the inputs. Press Run comparison to update.")
        if res.empty:
            ui.note("No test-set passenger matches this group. Remove a filter.", warn=True)
        else:
            best = res.loc[res["F1 stressed"].idxmax()]
            worst = res.loc[res["F1 drop (pts)"].idxmax()]
            # 95% binomial half-width of accuracy on this sample: model gaps smaller than this are sampling noise
            acc = float(res["Accuracy"].median())
            half = 1.96 * np.sqrt(acc * (1 - acc) / n_used) * 100
            stress_txt = (f"{hide}% of ratings hidden" + (f" and {delay} extra minutes of delay" if delay else "")
                          if hide or delay else "no stress added")
            ui.note(f"<b>In short.</b> On this group ({stress_txt}), <b>{best['Model']}</b> keeps the highest F1 "
                    f"({best['F1 stressed']:.3f}). F1 is a 0-1 score that balances hits and false alarms. "
                    f"{worst['Model']} drops the most ({worst['F1 drop (pts)']:.1f} pts). "
                    f"With {n_used:,} passengers, accuracy gaps smaller than about ±{half:.1f} pts are just chance.")
            k = st.columns(4)
            k[0].markdown(ui.kpi("Passengers scored", f"{n_used:,}"), unsafe_allow_html=True)
            k[1].markdown(ui.kpi("Satisfied in group", f"{share_sat*100:.0f}%"), unsafe_allow_html=True)
            k[2].markdown(ui.kpi("Best F1 under stress", best["Model"], ui.ACCENT, f"F1 {best['F1 stressed']:.3f}"),
                          unsafe_allow_html=True)
            k[3].markdown(ui.kpi("Largest F1 drop", worst["Model"], sub=f"−{worst['F1 drop (pts)']:.1f} pts F1"),
                          unsafe_allow_html=True)
            st.write("")
            long = res.melt(id_vars=["Model"], value_vars=["F1", "F1 stressed"], var_name="Condition", value_name="v")
            long["Condition"] = long["Condition"].map({"F1": "Clean", "F1 stressed": "Stressed"})
            order = res.sort_values("F1 stressed", ascending=False)["Model"].tolist()
            y_enc = alt.Y("Model:N", sort=order, title=None)
            link = alt.Chart(res).mark_rule(color=ui.MUTED, strokeWidth=2).encode(
                y=y_enc, x=alt.X("F1:Q", title="F1", scale=alt.Scale(zero=False)), x2="F1 stressed:Q")
            dots = alt.Chart(long).mark_circle(size=110, opacity=1).encode(
                y=y_enc, x="v:Q",
                color=alt.Color("Condition:N", scale=alt.Scale(domain=["Clean", "Stressed"], range=[ui.TEXT2, ui.ACCENT]),
                                legend=ui.bottom_legend(2)),
                tooltip=["Model", "Condition", alt.Tooltip("v:Q", title="F1", format=".3f")])
            st.markdown("#### How much does stress hurt each model?")
            st.altair_chart(ui.themed((link + dots).properties(height=34 * len(res) + 40)), width="stretch")
            ui.table(res.drop(columns="key").rename(columns={"F1 stressed": "F1 under stress"}),
                     fmt={"F1 drop (pts)": "{:+.1f}"}, best=["Accuracy", "Recall", "F1", "MCC", "F1 under stress"])
            st.caption("Each line joins a model's clean and stressed F1; a longer line means a bigger drop. "
                       "Every model says 'satisfied' at 50% or more. Same random seed each run, so results repeat. "
                       "Here ratings are hidden at random. In the real survey a 0 is not random (passengers who rate "
                       "wifi 0 are almost all satisfied), so read this as a worst case, not a forecast.")

with tab_over:
    order = ui.MEMBER_MODELS + ["xgb_mono"] + ui.BASELINES
    metric_cols = ui.METRICS
    rows = [{"Model": ui.mname(k), "Owner": ui.MODEL_INFO[k]["role"],
             **{c: m[k].get(c) for c in metric_cols}, "Fit (s)": m[k].get("fit_seconds")}
            for k in order if k in m]
    table = pd.DataFrame(rows)
    table["Fit (s)"] = pd.to_numeric(table["Fit (s)"], errors="coerce")

    best = max(ui.MEMBER_MODELS, key=lambda k: m[k]["F1"])
    gain = (m[best]['Accuracy'] - m['rule']['Accuracy']) * 100
    ui.note(f"<b>In short.</b> On the test set (hold-out), <b>{ui.mname(best)}</b> gets the most right: "
            f"F1 {m[best]['F1']:.4f}, accuracy {m[best]['Accuracy']*100:.2f}%. That is {gain:.1f} pts more accurate "
            "than the simple business rule. We only report this; the models were picked on cross-validation.")
    k = st.columns(4)
    # reported, not selected: the headline model is chosen on CV (Model Building), never on this test set
    k[0].markdown(ui.kpi("Highest test-set F1", ui.mname(best), ui.ACCENT, "for reporting only; picked on cross-validation"),
                  unsafe_allow_html=True)
    k[1].markdown(ui.kpi("Its accuracy", f"{m[best]['Accuracy']*100:.2f}%"), unsafe_allow_html=True)
    k[2].markdown(ui.kpi("Its ROC-AUC", f"{m[best]['ROC-AUC']:.4f}", sub="how well it ranks passengers, 1 = perfect"),
                  unsafe_allow_html=True)
    k[3].markdown(ui.kpi("Accuracy gain vs rule", "+{d:.1f} pts".format(d=gain)), unsafe_allow_html=True)
    st.write("")

    st.markdown("#### Which model gets the most right?")
    ui.table(table, fmt={c: "{:.4f}" for c in metric_cols} | {"Fit (s)": "{:.1f}"}, best=metric_cols, muted=["Owner"])
    st.caption("Best value per column in amber. Precision: of passengers called satisfied, the share who really are. "
               "Recall: of truly satisfied passengers, the share found. MCC: a fair score even when one class is "
               "bigger. Fit (s): seconds to train the final model.")

    curve_keys = ui.MEMBER_MODELS + ["rule"]
    roc_rows, pr_rows = [], []
    for key in curve_keys:
        fpr, tpr, _ = roc_curve(y, preds[key])
        idx = slice(None, None, max(1, len(fpr) // 300))  # thin the curve for plotting speed
        roc_rows.append(pd.DataFrame({"x": fpr[idx], "y": tpr[idx], "model": ui.mname(key)}))
        prec, rec, _ = precision_recall_curve(y, preds[key])
        idx = slice(None, None, max(1, len(prec) // 300))
        pr_rows.append(pd.DataFrame({"x": rec[idx], "y": prec[idx], "model": ui.mname(key)}))

    left, right = st.columns(2, gap="large")
    # Every member sits in the top-left corner on a 0-1 axis; zoom there so the curves can be told apart.
    zoom = [(left, roc_rows, "ROC curve (closer to the top-left is better)",
             "False positive rate (unhappy called satisfied)", "True positive rate (satisfied found)",
             [0, 0.3], [0.7, 1]),
            (right, pr_rows, "Precision-recall curve (closer to the top-right is better)", "Recall", "Precision",
             [0.7, 1], [0.7, 1])]
    for col, data, title, xt, yt, xd, yd in zoom:
        with col:
            st.markdown(f"#### {title}")
            ch = alt.Chart(pd.concat(data)).mark_line(strokeWidth=2, clip=True).encode(
                x=alt.X("x:Q", title=xt, scale=alt.Scale(domain=xd)), y=alt.Y("y:Q", title=yt, scale=alt.Scale(domain=yd)),
                color=alt.Color("model:N", scale=ui.color_scale(curve_keys), legend=ui.bottom_legend(3)))
            st.altair_chart(ui.themed(ch.properties(height=300)), width="stretch")
    st.caption("ROC-AUC: " + " · ".join(f"{ui.mname(k)} {m[k]['ROC-AUC']:.4f}" for k in curve_keys if k in m)
               + ". Both charts are zoomed in so the models can be told apart. The business rule is far worse, "
                 "so only its edge shows.")

with tab_err:
    error_analysis.render()

with tab_duel:
    duel_keys = [k for k in ui.MEMBER_MODELS + ["xgb_mono", "rule"] if k in preds]
    a, b = st.columns(2)
    m1 = a.selectbox("Model A", duel_keys, index=0, format_func=ui.mname)
    m2 = b.selectbox("Model B", duel_keys, index=3, format_func=ui.mname)
    pa, pb = (preds[m1] >= .5).astype(int).to_numpy(), (preds[m2] >= .5).astype(int).to_numpy()
    ra, rb = pa == y, pb == y
    only_a, only_b = int((ra & ~rb).sum()), int((~ra & rb).sum())
    # McNemar test (continuity-corrected) on the discordant pairs
    if only_a + only_b:
        from scipy.stats import chi2
        stat = (abs(only_a - only_b) - 1) ** 2 / (only_a + only_b)
        pval = float(chi2.sf(stat, 1))
        winner = ui.mname(m1 if only_a > only_b else m2)
        ui.note("<b>In short.</b> " + ("<b>{w}</b> is really better: the gap is too big to be luck.".format(w=winner)
                if pval < 0.05 else "The gap between these two models could just be luck.")
                + f" (McNemar test, which checks if the gap is bigger than chance: χ² = {stat:.1f}, p = {pval:.2g}; "
                  "p < 0.05 means a real difference.)")
    # 2x2 grid: rows = Model A right/wrong, columns = Model B right/wrong, so each count sits under its model name
    na, nb = ui.mname(m1), ui.mname(m2)
    both_ok, both_bad = int((ra & rb).sum()), int((~ra & ~rb).sum())
    grid = pd.DataFrame([
        {"A": f"{na} right", "B": f"{nb} right", "n": both_ok, "what": "Both right", "fill": "#1f3a2e"},
        {"A": f"{na} right", "B": f"{nb} wrong", "n": only_a, "what": f"Only {na} right",
         "fill": ui.MODEL_COLORS.get(m1, ui.ACCENT)},
        {"A": f"{na} wrong", "B": f"{nb} right", "n": only_b, "what": f"Only {nb} right",
         "fill": ui.MODEL_COLORS.get(m2, ui.ACCENT)},
        {"A": f"{na} wrong", "B": f"{nb} wrong", "n": both_bad, "what": "Both wrong", "fill": ui.BAD}])
    grid["label"] = grid["what"] + ": " + grid["n"].map("{:,}".format)
    grid["ink"] = ["#ffffff", "#0e1117", "#0e1117", "#ffffff"]  # dark text on the light model colours
    x = alt.X("B:N", sort=[f"{nb} right", f"{nb} wrong"], title=f"Model B · {nb}",
              axis=alt.Axis(orient="top", labelAngle=0))
    yy = alt.Y("A:N", sort=[f"{na} right", f"{na} wrong"], title=f"Model A · {na}")
    cells = alt.Chart(grid).mark_rect(cornerRadius=6, stroke="#0e1117", strokeWidth=4).encode(
        x=x, y=yy, color=alt.Color("fill:N", scale=None), tooltip=["what", alt.Tooltip("n:Q", format=",")])
    text = alt.Chart(grid).mark_text(fontSize=17, fontWeight=600).encode(
        x=x, y=yy, text="label:N", color=alt.Color("ink:N", scale=None))
    st.altair_chart(ui.themed((cells + text).properties(height=220)), width="stretch")
    st.caption(f"All {len(y):,} test passengers, split by whether each model got them right. The two coloured "
               f"cells are where the models disagree ({only_a + only_b:,} passengers); only those count in the "
               "McNemar test above.")
    st.markdown("#### Which passengers do they disagree on?")
    # same model on both sides: keep one probability column (duplicate names crash st.dataframe)
    dis = preds.loc[pa != pb, C.FEATURE_COLS + list(dict.fromkeys([m1, m2])) + ["y_true"]].copy()
    dis["actual"] = dis.pop("y_true").map({1: "satisfied", 0: "dissatisfied"})
    for c in C.CAT_COLS:  # category values follow the app language like everywhere else
        dis[c] = dis[c].astype(str)
    dis[C.CLASS_COL] = dis[C.CLASS_COL].astype(str).map(lambda v: C.CABIN_NAMES.get(v, v))
    dis = dis.rename(columns={c: c for c in dis.columns if c not in (m1, m2)})
    st.dataframe(dis.head(300), hide_index=True, width="stretch", height=320,
                 column_config={m1: st.column_config.ProgressColumn(ui.mname(m1), min_value=0, max_value=1, format="%.2f"),
                                m2: st.column_config.ProgressColumn(ui.mname(m2), min_value=0, max_value=1, format="%.2f")})

with tab_over:  # second half of the Leaderboard tab: the shortlist and the pick
    st.divider()
    st.markdown("#### Which model to pick?")
    # Part A.7: shortlist on effectiveness, generalisation, efficiency, robustness and interpretability, not F1 alone.
    cv_path, rob_path = ui.EXP_DIR / "cv_final.csv", ui.EXP_DIR / "robustness.csv"
    if not cv_path.exists():
        ui.note("Needs the full experiments. Run <code>python train_full.py</code>.", warn=True)
    else:
        cv = pd.read_csv(cv_path)
        cv = cv[cv["stage"] == "Part B - tuned"].set_index("model")
        rob = pd.read_csv(rob_path) if rob_path.exists() else pd.DataFrame(columns=["test", "level", "model", "F1"])
        mono = ui.load_trust()["mono"]
        EXPLAIN = {"xgb": "Exact TreeSHAP, IF-THEN rules, monotone variant"}
        rows = []
        for key in [k for k in ui.MEMBER_MODELS if k in cv.index]:
            h = rob[rob["test"].str.startswith("Ratings hidden") & (rob["model"] == key)].set_index("level")["F1"]
            at20 = h[np.isclose(h.index.astype(float), 0.2)]
            rows.append({"key": key, "Model": ui.mname(key), "CV F1": cv.loc[key, "F1"], "CV std": cv.loc[key, "F1_std"],
                         "Hold-out F1": m[key]["F1"], "Hold-out - CV (pts)": (m[key]["F1"] - cv.loc[key, "F1"]) * 100,
                         "Predict (ms/row)": cv.loc[key, "predict_ms_per_row"], "Fit per fold (s)": cv.loc[key, "fit_s"],
                         "F1 lost, 20% ratings hidden (pts)": (h.get(0.0, np.nan) - at20.iloc[0]) * 100 if len(at20) else np.nan,
                         "Monotonic violations": mono.get(key, np.nan),
                         "Explanations": EXPLAIN.get(key, "Occlusion (model-agnostic)")})
        sl = pd.DataFrame(rows).set_index("key")
        top = sl["CV F1"].idxmax()
        tied = sl.index[sl["CV F1"] >= sl.loc[top, "CV F1"] - sl.loc[top, "CV std"]].tolist()
        fast, sturdy = sl["Predict (ms/row)"].idxmin(), sl["F1 lost, 20% ratings hidden (pts)"].idxmin()
        worst_gap = sl["Hold-out - CV (pts)"].abs().max()
        h = ui.HEADLINE
        ui.note(f"<b>In short.</b> The shortlist is <b>{', '.join(ui.mname(k) for k in tied)}</b>. Their cross-validation "
                f"(CV) F1 is too close to the best ({ui.mname(top)} {sl.loc[top, 'CV F1']:.4f}) to call a winner: "
                f"the gap is within one fold's normal spread. On the test set every model scores within "
                f"{worst_gap:.2f} pts of its CV F1, so none just memorised its training data. "
                f"Fastest: {ui.mname(fast)}. Least hurt by missing ratings: "
                f"{ui.mname(sturdy) if pd.notna(sturdy) else '-'}. "
                f"<b>{ui.mname(h)}</b> gives the single-passenger verdict: "
                + ("it is on the shortlist, " if h in tied else
                   f"it is {(sl.loc[top, 'CV F1'] - sl.loc[h, 'CV F1']) * 100:.2f} pts F1 behind on CV, ")
                + f"takes {sl.loc[h, 'Predict (ms/row)']:.2f} ms per passenger, and is the only model with exact "
                  "explanations, readable rules and a version where a better rating never lowers the score.")
        ui.table(sl.reset_index(drop=True),
                 fmt={"CV F1": "{:.4f}", "CV std": "{:.4f}", "Hold-out F1": "{:.4f}", "Hold-out - CV (pts)": "{:+.2f}",
                      "Predict (ms/row)": "{:.2f}", "Fit per fold (s)": "{:.0f}",
                      "F1 lost, 20% ratings hidden (pts)": "{:.1f}", "Monotonic violations": "{:.1%}"},
                 best=["CV F1", "Hold-out F1"], low_best=["Predict (ms/row)", "F1 lost, 20% ratings hidden (pts)",
                                                         "Monotonic violations"], muted=["Explanations"])
        st.caption("CV F1: score of the tuned model in cross-validation on all training rows. Hold-out - CV: test-set "
                   "F1 minus CV F1; near 0 means the CV score holds for new passengers. Predict and fit times show "
                   "speed. F1 lost: drop when 20% of ratings are hidden. "
                   "Monotonic violations: share of passengers whose chance of being satisfied goes down when one "
                   "rating goes up by a star; lower is better. Whether two models truly differ is tested in "
                   "Model Building → Is the gap real?")


with tab_rob:
    # Part A.2 / B.3: does the score hold on new passengers, and under damaged inputs?
    cv_path, rob_path = ui.EXP_DIR / "cv_final.csv", ui.EXP_DIR / "robustness.csv"
    if not (cv_path.exists() and rob_path.exists()):
        ui.note("Needs the full experiments. Run <code>python train_full.py --steps final analysis</code>.", warn=True)
    else:
        cv = pd.read_csv(cv_path)
        cv = cv[cv["stage"] == "Part B - tuned"].set_index("model")
        keys = [k for k in ui.MEMBER_MODELS if k in cv.index]
        held = pd.DataFrame({"Model": [ui.mname(k) for k in keys],
                             "CV F1 (training data)": [cv.loc[k, "F1"] for k in keys],
                             "Test F1 (new passengers)": [m[k]["F1"] for k in keys]})
        held["Difference (pts)"] = (held["Test F1 (new passengers)"] - held["CV F1 (training data)"]) * 100
        rb = pd.read_csv(rob_path)
        rb = rb[rb["model"].isin(keys)]
        hidden = rb[rb["test"].str.startswith("Ratings hidden")]
        noisy = rb[rb["test"].str.startswith("Gaussian")]
        lvl = sorted(hidden["level"].unique())[1]
        drop = (hidden[hidden["level"] == 0].set_index("model")["F1"]
                - hidden[hidden["level"] == lvl].set_index("model")["F1"])
        nd = (noisy[noisy["level"] == 0].set_index("model")["F1"]
              - noisy[noisy["level"] == noisy["level"].max()].set_index("model")["F1"])
        ui.note(f"<b>In short.</b> On new passengers every model scores within "
                f"{held['Difference (pts)'].abs().max():.2f} pts of its cross-validation F1, so the scores hold. "
                f"Hiding {lvl:.0%} of ratings cuts F1 by {drop.min() * 100:.1f}-{drop.max() * 100:.1f} pts (least for "
                f"{ui.mname(drop.idxmin())}); adding noise ({noisy['level'].max():g}× std) to age, distance and delays "
                f"costs at most {nd.max() * 100:.1f} pts. The models rely on complete service ratings far more than "
                "on trip details.")
        st.markdown("#### Does the score hold on new passengers?")
        ui.table(held, fmt={"CV F1 (training data)": "{:.4f}", "Test F1 (new passengers)": "{:.4f}",
                            "Difference (pts)": "{:+.2f}"}, best=["Test F1 (new passengers)"])
        st.caption("CV F1: 5-fold cross-validation on the 103,904 training passengers. Test F1: the 25,976 passengers "
                   "no model saw. A difference near 0 means the model generalises.")
        st.markdown("#### What if the inputs are damaged?")
        st.markdown("We damage the inputs on purpose and watch F1 fall, on 8,000 test passengers. Hidden ratings "
                    "are set to 0 (N/A), like a passenger who skips a question.")
        rb = rb.assign(model=rb["model"].map(ui.mname))
        titles = {"Gaussian": "Noise added (× the column's std)", "Ratings": "Share of ratings hidden"}
        for col, test in zip(st.columns(2, gap="large"), rb["test"].unique()):
            d = rb[rb["test"] == test]
            col.markdown(f"**{test}**")
            col.altair_chart(ui.themed(alt.Chart(d).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X("level:Q", title=titles[test.split()[0]],
                        axis=alt.Axis(format="%" if test.startswith("Ratings") else ".2f")),
                y=alt.Y("F1:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("model:N", scale=ui.color_scale(keys), legend=ui.bottom_legend(2)),
                tooltip=["model", "level", alt.Tooltip("F1:Q", format=".4f")]).properties(height=280)),
                width="stretch")
        st.caption("Test on a group (first tab) runs the same stress on any passenger group you choose.")

with tab_fair:
    # Part A.4: potential biases. Error rates per passenger group on the test set.
    fair_path = ui.EXP_DIR / "fairness.csv"
    if not fair_path.exists():
        ui.note("Needs <code>experiments/fairness.csv</code> from the full training run.", warn=True)
    else:
        fair = pd.read_csv(fair_path)
        a, b = st.columns(2)
        f_model = a.selectbox("Model", [k for k in ui.MEMBER_MODELS if k in set(fair["model"])], format_func=ui.mname,
                              index=ui.MEMBER_MODELS.index(ui.HEADLINE), key="fair_model")
        f_attr = b.selectbox("Compare groups by", fair["attribute"].drop_duplicates().tolist(), key="fair_attr")
        shown = fair[(fair["model"] == f_model) & (fair["attribute"] == f_attr)].copy()
        shown["Group"] = shown["group"].map(lambda v: C.CABIN_NAMES.get(v, v))
        gap = shown["missed_unhappy_rate"].max() - shown["missed_unhappy_rate"].min()
        hardest = shown.loc[shown["missed_unhappy_rate"].idxmax(), "Group"]
        ui.note(f"<b>In short.</b> By {f_attr.lower()}, {ui.mname(f_model)} misses unhappy passengers most often for "
                f"<b>{hardest}</b>; the gap between groups is {gap:.1%}. A gap is a signal to investigate (group size, "
                "how many are satisfied, input quality), not proof that the group causes the error.", warn=gap >= .05)
        long = shown.melt(["Group", "n"], ["missed_unhappy_rate", "false_alarm_rate"], var_name="Error", value_name="Rate")
        long["Error"] = long["Error"].map({"missed_unhappy_rate": "Missed unhappy", "false_alarm_rate": "False alarm"})
        st.altair_chart(ui.themed(alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Rate:Q", axis=alt.Axis(format="%"), title="Error rate within the group"),
            y=alt.Y("Group:N", title=None),
            yOffset="Error:N",
            color=alt.Color("Error:N", scale=alt.Scale(domain=["Missed unhappy", "False alarm"], range=[ui.BAD, ui.ACCENT]),
                            legend=ui.bottom_legend()),
            tooltip=["Group", "Error", alt.Tooltip("Rate:Q", format=".2%"), alt.Tooltip("n:Q", title="Passengers", format=",")]
        ).properties(height=max(120, 60 * len(shown)))), width="stretch")
        ui.table(shown[["Group", "n", "accuracy", "F1", "missed_unhappy_rate", "false_alarm_rate"]].rename(columns={
            "n": "Passengers", "accuracy": "Accuracy", "missed_unhappy_rate": "Missed unhappy",
            "false_alarm_rate": "False alarm"}),
            fmt={"Passengers": "{:,}", "Accuracy": "{:.4f}", "F1": "{:.4f}", "Missed unhappy": "{:.1%}",
                 "False alarm": "{:.1%}"}, low_best=["Missed unhappy", "False alarm"], best=["Accuracy", "F1"])
        st.caption("Missed unhappy: share of truly dissatisfied passengers the model calls satisfied. False alarm: share "
                   "of truly satisfied passengers called dissatisfied. Both on the 25,976 test passengers.")
