"""How the models were built: headline figures, one card per model and every Part A / Part B result from train_full.py."""
import json
import re
from itertools import combinations

import altair as alt
import pandas as pd
import streamlit as st

import ui
from src.evaluation import mcnemar, metrics_from_proba
from src.members import BY_KEY

ui.header("How the models were built",
          "Which model predicts passenger satisfaction best, and what did each building step add?")

OWNERS = ["Member 1", "Member 2", "Member 3", "Member 4"]
OWNER_COLORS = {"Baseline": "#4a5a73", "Member 1": "#5ab0ff", "Member 2": "#c792ea", "Member 3": "#3ddc97",
                "Member 4": "#f0b43c", "Shared": "#8b95a3"}
KEY_OWNER = {"knn": "Member 1", "svm": "Member 2", "mlp": "Member 3", "xgb": "Member 4"}


@st.cache_data
def load(name):
    """Read one experiment result file; team-ensemble rows are dropped and unreadable files
    return None so the tab shows 'not run' instead of crashing.
    """
    path = ui.EXP_DIR / name
    if not path.exists():
        return None
    try:
        if name.endswith(".json"):
            return json.loads(path.read_text())
        df = pd.read_parquet(path) if name.endswith(".parquet") else pd.read_csv(path)
    except Exception as exc:  # truncated / corrupt result file: show "not run" instead of crashing
        st.warning(f"Could not read {name}: {exc}")
        return None
    # the team ensemble and the majority-class Dummy are not shown in the app: drop their rows
    if "owner" in df:
        df = df[df["owner"] != "Team"]
    for c in ("model", "A", "B"):
        if c in df:
            df = df[~df[c].astype(str).str.match(r"(team|dummy)$|Dummy", case=False)]
    return df.reset_index(drop=True)


def missing(step):
    """Note telling the user which training step produces the missing results."""
    ui.note("These results are not ready yet. Run <code>python train_full.py --steps {s}</code> to create them.".format(s=step), warn=True)


def conclusion(text):
    """One-line takeaway at the top of a tab."""
    ui.note(f"<b>In short.</b> {text}")


def owner_scale():
    """Fixed colour per member / baseline."""
    return alt.Scale(domain=[o for o in OWNER_COLORS], range=list(OWNER_COLORS.values()))


def pts(v):
    """Score difference in percentage points."""
    return f"{v * 100:+.2f} pts"


COLUMN_NAMES = {"model": "Model", "owner": "Owner", "stage": "Stage", "F1_std": "F1 spread (std)",
                "fit_s": "Training time (s)", "predict_ms_per_row": "Predict time (ms per passenger)",
                "model_family": "Model type", "strategy": "Strategy", "rows_used": "Rows used", "chi2": "Chi-square",
                "p_value": "p-value", "mean_diff": "Mean F1 difference (A - B)", "p_bonf": "p (Bonferroni)",
                "verdict": "Verdict", "only_A_right": "Only A correct", "only_B_right": "Only B correct"}


def localise(df):
    """Readable column names for display tables."""
    return df.rename(columns=COLUMN_NAMES)


# Settings of the run that produced these results (fall back to the code defaults).
CFG = {**ui.C.EXP, **((load("run_config.json") or {}).get("exp", {}))}
N_TRAIN = ui.load_metrics()["trained_on_rows"]
K = CFG["cv_folds"]
DOTS_NOTE = ("Dot = average score over {k} folds. Line = ± 1 std, how much the score moves between folds. "
             "The axis does not start at zero, so compare positions, not lengths.").format(k=K)


def metric_dots(df, metric="F1", height_per=26, color="owner"):
    """Dot (mean) + line (± 1 std) per model for a CV metric.

    Dots instead of bars: the scores sit in 0.90-0.96, so bars on a truncated axis would exaggerate small
    gaps. The rule baseline (F1 0.74) is left out of the chart, where it would squash the 0.92-0.96 range
    the members differ in; it stays in the table."""
    d = df[df["owner"] != "Baseline"].copy() if "owner" in df else df.copy()
    std = f"{metric}_std"
    d["lo"] = d[metric] - (d[std] if std in d else 0)
    d["hi"] = d[metric] + (d[std] if std in d else 0)
    order = d.sort_values(metric, ascending=False)["model"].drop_duplicates().tolist()
    base = alt.Chart(d).encode(y=alt.Y("model:N", sort=order, title=None))
    shown = [o for o in OWNER_COLORS if "owner" in d and o in set(d["owner"])]
    # no legend: every model name already starts with its member number
    col = (alt.Color("owner:N", scale=alt.Scale(domain=shown, range=[OWNER_COLORS[o] for o in shown]), legend=None)
           if color == "owner" else alt.value(ui.ACCENT))
    rule = base.mark_rule(strokeWidth=2).encode(
        x=alt.X("lo:Q", scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=4),
                title=f"{metric}, average of {K} folds ± 1 std"), x2="hi:Q",
        color=col)
    dot = base.mark_point(filled=True, size=70, opacity=1).encode(
        x=f"{metric}:Q", color=col,
        tooltip=["model", alt.Tooltip(f"{metric}:Q", format=".4f")] + ([alt.Tooltip(f"{std}:Q", format=".4f")]
                                                                       if std in d else []))
    # extra left padding: Vega measures the labels before the mono web font loads, so long ones got clipped
    return ui.themed((rule + dot).properties(height=max(120, height_per * len(d)),
                                             padding={"left": 64, "right": 8, "top": 8, "bottom": 8}))


@st.fragment(run_every=5)
def training_monitor():
    """Live view of train_full.py progress (refreshes every 5 s while the page is open)."""
    import time
    from src.progress import fmt_secs, read_status
    overall, running = read_status(ui.C.ARTIFACTS_FULL)
    if overall is None:
        return
    now = time.time()
    status = overall["status"]
    with st.container(border=True):
        st.markdown("#### Training progress")
        k = st.columns(3)
        k[0].markdown(ui.kpi("Status", status.capitalize(), ui.ACCENT if status == "running" else
                             (ui.GOOD if status == "done" else ui.BAD)), unsafe_allow_html=True)
        k[1].markdown(ui.kpi("Time so far", fmt_secs((overall["finished"] or now) - overall["started"])), unsafe_allow_html=True)
        k[2].markdown(ui.kpi("Time left (estimate)", fmt_secs(overall.get("eta_s")) if status == "running" else "-"),
                      unsafe_allow_html=True)
        steps_box = st.expander("Training steps") if status == "done" else st.container()
        for name, s in overall["steps"].items():
            frac = s["tasks_done"] / s["tasks_total"] if s["tasks_total"] else (1.0 if s["status"] == "done" else 0.0)
            took = fmt_secs((s["end"] or now) - s["start"]) if s["start"] else "-"
            steps_box.progress(min(frac, 1.0), text=f"{name} · {s['status']} · {s['tasks_done']}/{s['tasks_total']} · "
                                             f"{took} ({'estimate'} {fmt_secs(s['estimate_s'])})")
        for task in running:
            if task.get("kind") == "tuning":
                best = f"{task['best']:.4f}" if task.get("best") is not None else "-"
                st.caption("Tuning {m}: trial {d}/{n} · best F1 {b} · stopped early {p} · time left {e}".format(m=task["member"], d=task["done"], n=task["total"], b=best, p=task.get("pruned", 0), e=task.get("eta", "-")))


training_monitor()

if not ui.EXP_DIR.exists():
    ui.note("No results yet. The app is using quick <b>prototype</b> models. To build the real ones, run:"
              "<br><code>python train_full.py</code> (all steps, several hours) or one step at a time, e.g. "
              "<code>python train_full.py --steps baselines partA</code>.", warn=True)
    st.stop()



def headline():
    """Four figures a reader needs before the detail: the best member, its test-set F1, the floor, the scope."""
    final, boot = load("cv_final.csv"), load("stat_bootstrap.csv")
    hold = ui.load_metrics()["models"]
    if final is None:
        return
    tuned = final[final["stage"] == "Part B - tuned"].set_index("model")
    best = tuned["F1"].idxmax()
    sub = "highest average F1 over {k} cross-validation folds".format(k=K)
    if best != ui.HEADLINE:
        tp = ui.load_test_predictions()
        p = mcnemar(tp["y_true"], tp[best], tp[ui.HEADLINE])["p_value"]
        sub = ("tied with {h} on the test set (McNemar p = {p:.2f}); the app uses {h}" if p >= 0.05
               else "beats {h} on the test set (McNemar p = {p:.3f})").format(h=ui.mname(ui.HEADLINE), p=p)
    ci = boot[(boot["model"] == best) & (boot["metric"] == "F1")] if boot is not None else pd.DataFrame()
    ci_txt = "95% CI {lo:.3f} to {hi:.3f}".format(lo=ci["lo"].iloc[0], hi=ci["hi"].iloc[0]) if len(ci) else "test set"
    n_models = sum(len(set(d["model"])) for d in (load("cv_baselines.csv"), load("cv_partA.csv"), final) if d is not None)
    k = st.columns(4)
    k[0].markdown(ui.kpi("Best model in cross-validation", ui.mname(best), ui.ACCENT, sub), unsafe_allow_html=True)
    k[1].markdown(ui.kpi("Its F1 on the test set", f"{hold[best]['F1']:.3f}", sub=ci_txt), unsafe_allow_html=True)
    k[2].markdown(ui.kpi("Business-rule baseline F1", f"{hold['rule']['F1']:.3f}",
                         sub="best model is {d:+.1f} pts ahead".format(d=(hold[best]["F1"] - hold["rule"]["F1"]) * 100)),
                  unsafe_allow_html=True)
    k[3].markdown(ui.kpi("Models tried", f"{n_models}", sub="the baseline plus every Part A and Part B version"),
                  unsafe_allow_html=True)
    st.write("")


headline()

view = st.segmented_control("Focus", ["All"] + OWNERS, default="All", key="lab_focus")
st.caption("Focus shows one member's results. It does not change Missing values, Feature selection or "
           "Part B · blending, which are shared experiments.")


def num(v) -> str:
    """Tuned value for display: 4 significant digits for floats, other values unchanged."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return str(int(f)) if f.is_integer() else f"{f:.4g}"


def fact_sheet(key: str):
    """One member's algorithm, settings and scores on a single card."""
    mod = BY_KEY[key]
    part_a, final, boot = load("cv_partA.csv"), load("cv_final.csv"), load("stat_bootstrap.csv")
    params, hold = load("tuned_params_table.csv"), ui.load_metrics()["models"]
    with st.container(border=True):
        st.markdown(f"#### {mod.OWNER} · {ui.mname(key)}")
        st.caption(f"{mod.FAMILY} family · single model {mod.BASE_NAME} → ensemble {mod.ENSEMBLE_NAME}")
        # module docstring minus its title line: what the algorithm does and the advanced technique
        # unwrap the docstring's line breaks but keep its "- " bullet lists
        body = [re.sub(r"\n(?!- )", " ", par.strip()) for par in mod.__doc__.split("\n\n")[1:] if par.strip()]
        st.markdown("\n\n".join(body))
        rows = []
        if part_a is not None:
            mine = part_a[part_a["owner"] == mod.OWNER]
            for stage, label in (("Part A - base", "Single model, default settings"),
                                 ("Part A - ensemble", "Ensemble, default settings")):
                r = mine[mine["stage"] == stage]
                if len(r):
                    rows.append({"Step": label, "Scored on": f"Cross-validation, {K} folds", "F1": r["F1"].iloc[0],
                                 "Spread": "± {v:.4f} std".format(v=r["F1_std"].iloc[0])})
        tuned = final[(final["model"] == key) & (final["stage"] == "Part B - tuned")] if final is not None else pd.DataFrame()
        if len(tuned):
            rows.append({"Step": "Ensemble, tuned", "Scored on": f"Cross-validation, {K} folds", "F1": tuned["F1"].iloc[0],
                         "Spread": "± {v:.4f} std".format(v=tuned["F1_std"].iloc[0])})
        ci = boot[(boot["model"] == key) & (boot["metric"] == "F1")] if boot is not None else pd.DataFrame()
        rows.append({"Step": "Ensemble, tuned", "Scored on": "Test set", "F1": hold[key]["F1"],
                     "Spread": "95% CI {lo:.4f} to {hi:.4f}".format(lo=ci["lo"].iloc[0], hi=ci["hi"].iloc[0])
                     if len(ci) else "-"})
        ui.table(pd.DataFrame(rows), fmt={"F1": "{:.4f}"}, muted=["Scored on", "Spread"])
        if params is not None:
            mine = params[params["member"] == key]
            st.markdown("**Settings after tuning** · " + " · ".join(f"`{r.param}` {num(r.value)}" for r in mine.itertuples()))
        adv = final[(final["owner"] == mod.OWNER) & (final["stage"] == "Part B - advanced")] if final is not None else None
        if adv is not None and len(adv):
            st.markdown("**Advanced versions (cross-validation F1)** · " + " · ".join(
                f"{short(r.model)} {r.F1:.4f}" for r in adv.sort_values("F1", ascending=False).itertuples()))
        if len(tuned):
            st.caption("Training takes {f:.0f} s per fold · predicting takes {p:.2f} ms per passenger".format(
                f=tuned["fit_s"].iloc[0], p=tuned["predict_ms_per_row"].iloc[0]))


def focus(df):
    """Filter a results table to the member chosen in the Focus control."""
    if df is None or view in (None, "All") or "owner" not in df:
        return df
    return df[df["owner"].isin([view, "Baseline"])]


def focus_keys(keys):
    """Model keys belonging to the member chosen in the Focus control."""
    return [k for k in keys if view in (None, "All") or KEY_OWNER.get(k) == view]


TUNE_NAMES = {"knn": "M1 · Bagged KNN", "svm": "M2 · Bagged SVM", "mlp": "M3 · MLP Ensemble",
              "xgb": "M4 · XGBoost"}
DEFAULT_ROW = {"knn": "1. Bagging-KNN (default)", "svm": "2. Bagging-SVM (default)",
               "mlp": "3. Seed-bagged MLP (default)", "xgb": "4. XGBoost (default)"}


def last_improvement(t: pd.DataFrame) -> int:
    """Trial number at which the best inner-CV F1 last went up."""
    done = t[t["state"] == "COMPLETE"].sort_values("number")
    best = done["value"].cummax()
    return int(done.loc[best.diff().fillna(1) > 0, "number"].max())


def convergence_chart(t: pd.DataFrame, key: str) -> alt.Chart:
    """One member's Optuna run: every trial (hollow = pruned), best-so-far line, default (trial 0) and best trial."""
    color = ui.MODEL_COLORS[key]
    t = t.sort_values("number").copy()
    t["Trial"] = t["state"].map({"COMPLETE": "Completed", "PRUNED": "Stopped early"})
    done = t[t["state"] == "COMPLETE"].copy()
    done["best"] = done["value"].cummax()
    last = pd.DataFrame([{"number": int(t["number"].max()), "best": done["best"].iloc[-1]}])
    done = pd.concat([done[["number", "best"]], last], ignore_index=True)
    default = float(t.loc[t["number"] == 0, "value"].iloc[0])
    best = done.iloc[-1:].assign(label=lambda d: d["best"].map(lambda v: f"best {v:.4f}"))
    best["number"] = int(t.loc[t["state"] == "COMPLETE"].sort_values("value").iloc[-1]["number"])
    lo = float(t["value"].quantile(0.05))
    y = alt.Y("value:Q", title=f"F1 during tuning ({CFG['inner_folds']}-fold cross-validation)",
              scale=alt.Scale(zero=False, domain=[lo - 0.002, best["best"].iloc[0] + 0.004], clamp=True))
    x = alt.X("number:Q", title="Trial (one set of settings tried)", scale=alt.Scale(domain=[0, int(t["number"].max())]))
    tip = [alt.Tooltip("number:Q", title="Trial"), alt.Tooltip("value:Q", title="F1", format=".4f"), "Trial:N"]
    dots = alt.Chart(t.dropna(subset=["value"])).mark_point(size=46, strokeWidth=1.5).encode(
        x=x, y=y, tooltip=tip,
        color=alt.value("#8b95a3"),
        fill=alt.Fill("Trial:N", scale=alt.Scale(domain=["Completed", "Stopped early"], range=["#8b95a3", "transparent"]),
                      legend=ui.bottom_legend()),
        opacity=alt.value(0.75))
    line = alt.Chart(done).mark_line(interpolate="step-after", strokeWidth=2.5, color=color).encode(
        x="number:Q", y=alt.Y("best:Q"))
    rule = alt.Chart(pd.DataFrame([{"v": default, "t": f"default {default:.4f}"}])).mark_rule(
        strokeDash=[5, 4], color="#e4e8ee", opacity=.7).encode(y="v:Q")
    rule_txt = alt.Chart(pd.DataFrame([{"v": default, "t": f"default settings {default:.4f}", "x": int(t["number"].max())}])
                         ).mark_text(align="right", dy=10, fontSize=11, color="#a7b0bd").encode(x="x:Q", y="v:Q", text="t:N")
    star = alt.Chart(best).mark_point(shape="diamond", size=170, filled=True, color=color, stroke="#0e1218",
                                      strokeWidth=1.5).encode(x="number:Q", y="best:Q")
    star_txt = alt.Chart(best).mark_text(dy=-14, fontSize=11, fontWeight=600, color="#e4e8ee").encode(
        x="number:Q", y="best:Q", text="label:N")
    return (dots + line + rule + rule_txt + star + star_txt).properties(height=250, title=TUNE_NAMES[key])


def before_after(cv: dict, metric: str) -> alt.Chart:
    """Each algorithm's default ('Before') vs tuned ('After') score as dots with ± 1 std lines (K-fold CV, all rows)."""
    rows = [{"Algorithm": TUNE_NAMES[k], "Settings": s, "value": float(v[s][metric]),
             "std": float(v[s].get(f"{metric}_std", 0) or 0)} for k, v in cv.items() for s in ("Before", "After")]
    d = pd.DataFrame(rows).assign(lo=lambda x: x["value"] - x["std"], hi=lambda x: x["value"] + x["std"])
    order = [TUNE_NAMES[k] for k in cv]
    y = alt.Y("Algorithm:N", sort=order, title=None, axis=alt.Axis(labelLimit=220))
    off = alt.YOffset("Settings:N", sort=["Before", "After"])
    settings = alt.Color("Settings:N", scale=alt.Scale(domain=["Before", "After"], range=["#8b95a3", ui.ACCENT]),
                         sort=["Before", "After"],
                         legend=ui.bottom_legend(labelExpr="datum.label == 'Before' ? 'Before tuning (default settings)'"
                                                           " : 'After tuning (best settings found)'"))
    rule = alt.Chart(d).mark_rule(strokeWidth=2).encode(
        y=y, yOffset=off, color=settings,
        x=alt.X("lo:Q", scale=alt.Scale(zero=False), title=f"{metric}, average of {K} folds ± 1 std"), x2="hi:Q")
    dot = alt.Chart(d).mark_point(filled=True, size=80, opacity=1).encode(
        y=y, yOffset=off, color=settings, x="value:Q",
        tooltip=["Algorithm", "Settings", alt.Tooltip("value:Q", title=metric, format=".4f"),
                 alt.Tooltip("std:Q", title="std", format=".4f")])
    return (rule + dot).properties(height=70 * len(cv))


def tuning_tab(trials: pd.DataFrame, params: pd.DataFrame | None):
    """Tuning evidence: before vs after per algorithm, convergence curves, search space."""
    st.markdown("Tuning means searching for better settings. Every model got the same budget: **{n} Optuna trials** "
                "(each trial tries one set of settings) on the same {r:,}-row sample, scored by F1 with {f}-fold "
                "cross-validation. **Before** = default settings. **After** = the best settings found. Both are then "
                "scored with the same {k}-fold cross-validation on all {t:,} training rows.".format(
                    r=CFG["tune_rows"], n=CFG["n_trials"], f=CFG["inner_folds"], k=K, t=N_TRAIN))
    keys = focus_keys(list(KEY_OWNER))
    final, partA = load("cv_final.csv"), load("cv_partA.csv")
    cv = {}
    if final is not None and partA is not None:
        for k in keys:
            d = partA.loc[partA["model"] == DEFAULT_ROW[k]]
            f = final.loc[final["model"] == k]
            if len(d) and len(f):
                cv[k] = {"Before": d.iloc[0], "After": f.iloc[0]}

    # 1) Before vs After, all algorithms
    if cv:
        # a gain counts as clear only when it is larger than the fold-to-fold spread of both settings
        verdicts = {k: (float(v["After"]["F1"]) - float(v["Before"]["F1"]),
                        max(float(v["After"]["F1_std"]), float(v["Before"]["F1_std"]))) for k, v in cv.items()}
        clear = [TUNE_NAMES[k] for k, (g, s) in verdicts.items() if g > s]
        noise = [TUNE_NAMES[k] for k, (g, s) in verdicts.items() if g <= s]
        conclusion(("Tuning clearly raised F1 for {c}".format(c=", ".join(clear)) if clear else "Tuning gave no clear gain")
                   + ("; for {n} the change is smaller than the normal fold-to-fold wobble, so the default settings "
                      "were already close to their best".format(n=", ".join(noise)) if noise else "") + ".")
        st.markdown("#### Did tuning help?")
        metric = st.segmented_control("Metric", ui.METRICS, default="F1", key="tune_ba_metric") or "F1"
        st.altair_chart(ui.themed(before_after(cv, metric)), width="stretch")
        tbl = pd.DataFrame([{"Algorithm": TUNE_NAMES[k], "Metric": m, "Before": float(v["Before"][m]),
                             "After": float(v["After"][m]),
                             "Change (pts)": (float(v["After"][m]) - float(v["Before"][m])) * 100}
                            for k, v in cv.items() for m in ui.METRICS])
        wide = tbl.pivot(index="Algorithm", columns="Metric", values="Change (pts)")[ui.METRICS].reindex(
            [TUNE_NAMES[k] for k in cv])
        st.markdown("Change from tuning on each metric, in pts (above zero = better):")
        ui.table(wide.reset_index(), fmt={m: "{:+.2f}" for m in ui.METRICS}, signed=ui.METRICS)
        gains = ", ".join(f"{TUNE_NAMES[k].split(' · ')[1]} {pts(g)} (std ±{s * 100:.2f})" for k, (g, s) in verdicts.items())
        st.caption(f"F1 change, with the fold-to-fold std in brackets: {gains}. Caveat: the {CFG['tune_rows']:,} "
                   "tuning rows are also part of the training data scored here, so the 'After' scores may be "
                   "slightly optimistic. The test set on Compare the models is the fair check.")
        with st.expander("Before / after values for every metric"):
            ui.table(tbl, fmt={"Before": "{:.4f}", "After": "{:.4f}", "Change (pts)": "{:+.2f}"},
                     signed=["Change (pts)"])

    # 2) how the search got there: convergence curves, one panel per algorithm
    st.markdown("#### How did the search find the best settings?")
    for i in range(0, len(keys), 2):
        row = st.columns(2)
        for c, k in zip(row, keys[i:i + 2]):
            c.altair_chart(ui.themed(convergence_chart(trials[trials["member"] == k], k)), width="stretch")
    n = CFG["n_trials"]
    late = {k: last_improvement(trials[trials["member"] == k]) for k in keys}
    flat = [f"{TUNE_NAMES[k].split(' · ')[1]} (last gain at trial {t})" for k, t in late.items() if t < 0.85 * n]
    still = [f"{TUNE_NAMES[k].split(' · ')[1]} (last gain at trial {t})" for k, t in late.items() if t >= 0.85 * n]
    st.caption(f"Each point is one trial, scored on the {CFG['tune_rows']:,}-row tuning sample. The line is the best "
               "score so far. Dashed line = default settings. Diamond = chosen settings. Hollow points were "
               "stopped early because they looked weak. "
               + (f"Levelled off before the end: {', '.join(flat)}. " if flat else "")
               + (f"Still improving near the end of the {n} trials: {', '.join(still)}, so more trials might "
                  "help." if still else f"Every search had levelled off, so {n} trials were enough."))

    # 3) parameter sensitivity: what the search explored
    st.markdown("#### Which settings did the search try?")
    a, b = st.columns(2)
    k = a.selectbox("Model", keys, format_func=lambda x: TUNE_NAMES[x], key="tune_sens_model")
    t = trials[(trials["member"] == k)].dropna(subset=["value"])
    pcols = [c for c in t.columns if c.startswith("params_") and t[c].notna().any()]
    p = b.selectbox("Setting", pcols, format_func=lambda x: x.removeprefix("params_"), key="tune_sens_param")
    best_n = int(t.loc[t["state"] == "COMPLETE"].sort_values("value").iloc[-1]["number"])
    s = t[[p, "value", "number", "state"]].dropna().assign(
        Selected=lambda x: x["number"].eq(best_n).map({True: "Selected", False: "Other trials"}))
    numeric = pd.api.types.is_numeric_dtype(s[p]) and s[p].nunique() > 3
    xe = alt.X(f"{p}:{'Q' if numeric else 'N'}", title=p.removeprefix("params_"),
               scale=alt.Scale(type="log") if numeric and s[p].min() > 0 and s[p].max() / s[p].min() > 50 else alt.Undefined)
    sc = alt.Chart(s).mark_point(filled=True, strokeWidth=0).encode(
        x=xe, y=alt.Y("value:Q", title="F1 during tuning", scale=alt.Scale(zero=False)),
        size=alt.Size("Selected:N", scale=alt.Scale(domain=["Other trials", "Selected"], range=[60, 260]), legend=None),
        color=alt.Color("Selected:N", scale=alt.Scale(domain=["Other trials", "Selected"],
                                                      range=["#8b95a3", ui.MODEL_COLORS[k]]), legend=ui.bottom_legend()),
        tooltip=[alt.Tooltip("number:Q", title="Trial"), alt.Tooltip(f"{p}:{'Q' if numeric else 'N'}"),
                 alt.Tooltip("value:Q", title="F1", format=".4f"), "state"])
    st.altair_chart(ui.themed(sc.properties(height=280)), width="stretch")
    st.caption("Each point is one trial. If the large dot sits at a clear peak, the chosen value is in the best area searched.")

    with st.expander("Trial counts and chosen settings"):
        counts = (trials[trials["member"].isin(keys)].groupby("member")["state"].value_counts().unstack(fill_value=0)
                  .rename(index=TUNE_NAMES).rename_axis("Algorithm").reset_index())
        ui.table(counts.rename(columns=str.capitalize))
        if params is not None:
            ui.table(params[params["member"].isin(keys)].assign(member=lambda d: d["member"].map(TUNE_NAMES),
                                                                value=lambda d: d["value"].map(num))
                     .rename(columns={"member": "Algorithm", "param": "Setting", "value": "Tuned value"}))


def short(model: str) -> str:
    """'2. Bagging-SVM (default)' -> 'Bagging-SVM'."""
    return model.split(". ", 1)[-1].replace(" (default)", "")


tab_sheets, *tabs = st.tabs(["Each model", "Part A · default settings", "Missing values", "Feature selection",
                              "Tuning", "Part B · final models", "Part B · blending", "Is the gap real?",
                              "Learning curves", "Stress test"])
tab_blend = tabs.pop(5)  # keeps the tabs[i] numbering below unchanged

BLEND_HOW = {"Equal-weight soft vote": "Plain average of the four models' chances",
             "Tuned-weight soft vote": "Weighted average; weights learned on practice predictions",
             "Stacking (decision-tree meta)": "A small decision tree learns how to mix the four chances"}

with tab_blend:
    # Part B.2: combine DIFFERENT models. Read directly, because load() hides team rows on the other tabs.
    path, final = ui.EXP_DIR / "cv_team.csv", load("cv_final.csv")
    if not path.exists() or final is None:
        missing("final team")
    else:
        team = pd.read_csv(path)
        cfg = load("team.json") or {}
        hold, tp = ui.load_metrics()["models"], ui.load_test_predictions()
        tuned = final[final["stage"] == "Part B - tuned"]
        top = tuned.loc[tuned["F1"].idxmax()].copy()
        oof = ui.load_oof()
        if oof is not None and top["model"] in oof:
            # same yardstick as the blends: metrics on the pooled out-of-fold predictions, not the mean over folds
            top.update(pd.Series(metrics_from_proba(oof["y_true"].to_numpy(), oof[top["model"]].to_numpy())))
        blend = team.loc[team["F1"].idxmax()]
        gain = (blend["F1"] - top["F1"]) * 100
        p = mcnemar(tp["y_true"], tp["team"], tp[top["model"]])["p_value"] if "team" in tp else None
        weights = sorted(zip(cfg.get("members", []), cfg.get("weights", [])), key=lambda kv: -kv[1])
        w_txt = ", ".join(f"{ui.mname(k)} {w:.0%}" for k, w in weights)
        conclusion(
            f"Mixing the four different models works best as a <b>{blend['model'].lower()}</b>: cross-validation F1 "
            f"{blend['F1']:.4f}, {gain:+.2f} pts over the best single model ({ui.mname(top['model'])}). "
            + (f"On the test set it scores {hold['team']['F1']:.4f} vs {hold[top['model']]['F1']:.4f}, "
               f"{'a tie' if p >= 0.05 else 'a real gain'} (McNemar p = {p:.2f}). " if p is not None else "")
            + (f"The learned weights are {w_txt}: the blend leans on the two strongest models, because KNN and SVM "
               "mostly get wrong the same passengers (Compare the models → Mistakes). " if w_txt else "")
            + "The app still uses XGBoost alone for each passenger: the gain is small, and the blend needs all four "
              "models to run and loses XGBoost's exact explanations.")
        rows = [{"Model": r["model"], "How it mixes": BLEND_HOW.get(r["model"], "-"), **{m: r[m] for m in ui.METRICS}}
                for _, r in team.iterrows()]
        rows.append({"Model": f"{ui.mname(top['model'])} alone (best single model)", "How it mixes": "No mixing",
                     **{m: top[m] for m in ui.METRICS}})
        ui.table(pd.DataFrame(rows), fmt={m: "{:.4f}" for m in ui.METRICS}, best=ui.METRICS, muted=["How it mixes"])
        st.caption("All rows are scored on the same 5-fold practice predictions on the training data: each passenger is "
                   "scored by models that did not see them, and the weights and the stacking tree are learned from "
                   "those predictions only, so nothing leaks from the test set.")

with tab_sheets:
    conclusion(f"One card per member. An ensemble combines many models into one answer. Each model is first scored "
               f"with {K}-fold cross-validation: it learns from {K - 1} parts of the training data and is checked on "
               f"the last part, {K} times over. Then it is scored once on the test set (hold-out), kept aside while "
               "the models were built.")
    sheet_keys = focus_keys(ui.MEMBER_MODELS)
    for i in range(0, len(sheet_keys), 2):
        for col, key in zip(st.columns(2, gap="medium"), sheet_keys[i:i + 2]):
            with col:
                fact_sheet(key)

with tabs[0]:
    base_df, partA = load("cv_baselines.csv"), load("cv_partA.csv")
    if partA is None:
        missing("baselines partA")
    else:
        # ensemble vs its own single model, per member; a gap smaller than the fold spread is noise
        lines, worse = [], []
        for o in OWNERS:
            b = partA[(partA["owner"] == o) & (partA["stage"] == "Part A - base")]
            e = partA[(partA["owner"] == o) & (partA["stage"] == "Part A - ensemble")]
            if not (len(b) and len(e)):
                continue
            b, e = b.iloc[0], e.iloc[0]
            g, s = e["F1"] - b["F1"], max(e["F1_std"], b["F1_std"])
            lines.append(f"{short(e['model'])} vs {short(b['model'])} {pts(g)}"
                         + ("" if abs(g) > s else " (within normal fold-to-fold wobble)"))
            if g < -s:
                worse.append(o)
        text = "With default settings, ensemble vs single model: " + "; ".join(lines) + "."
        if "Member 2" in worse:
            fin = load("cv_final.csv")
            tuned = fin.loc[fin["model"] == "svm", "F1"] if fin is not None else pd.Series(dtype=float)
            base_svm = partA.loc[(partA["owner"] == "Member 2") & (partA["stage"] == "Part A - base"), "F1"].iloc[0]
            text += (" Bagged SVM does worse than the single SVM. Each of its default bags (random samples) trains on "
                     "only 6,000 rows, while the single SVM sees 20,000"
                     + ("; tuning (bigger bags, other C and gamma) fixes this, see Part B · final models."
                        if len(tuned) and tuned.iloc[0] > base_svm else "."))
        conclusion(text)
        df = focus(pd.concat([d for d in [base_df, partA] if d is not None], ignore_index=True))
        st.markdown(f"Part A: every model with default settings, scored with the same {K}-fold cross-validation "
                    f"on all {N_TRAIN:,} training rows.")
        metric = st.selectbox("Metric", ui.METRICS, index=ui.METRICS.index("F1"), key="pa_metric")
        st.altair_chart(metric_dots(df, metric), width="stretch")
        st.caption(DOTS_NOTE + " The business-rule baseline scores far lower, so it is only in the table below.")
        cols = ["model", "owner", "stage", *ui.METRICS, "F1_std", "fit_s", "predict_ms_per_row"]
        ui.table(localise(df[cols].sort_values("F1", ascending=False)),
                 fmt={**{c: "{:.4f}" for c in [*ui.METRICS, "F1 spread (std)"]}, "Training time (s)": "{:.1f}",
                      "Predict time (ms per passenger)": "{:.3f}"},
                 best=ui.METRICS, muted=["Owner", "Stage"])
        folds = load("folds_partA.csv")
        if folds is not None:
            folds = focus(folds)
            box = alt.Chart(folds).mark_boxplot(size=18).encode(
                x=alt.X("F1:Q", scale=alt.Scale(zero=False)), y=alt.Y("model:N", title=None),
                color=alt.Color("owner:N", scale=owner_scale(), legend=None))
            st.markdown(f"#### How steady is each model across the {K} folds?")
            st.altair_chart(ui.themed(box.properties(height=30 * folds["model"].nunique())), width="stretch")

with tabs[1]:
    df, meta = load("cv_missing.csv"), load("missing_meta.json")
    if df is None:
        missing("missing")
    else:
        df = df.copy()
        df[["model_family", "strategy"]] = df["model"].str.split(" \\| ", expand=True)
        # 'Drop incomplete rows' scores a smaller row set, so it is not comparable with the other strategies
        same_rows = df[df["rows_used"] == df["rows_used"].max()]
        spread = same_rows.groupby("model_family")["F1"].agg(lambda v: v.max() - v.min())
        noise = same_rows.groupby("model_family")["F1_std"].mean()
        verdict = "; ".join(f"{fam}: strategies differ by {spread[fam] * 100:.2f} pts, while folds vary by "
                            f"{noise[fam] * 100:.2f} pts (std)" for fam in spread.index)
        conclusion(verdict + ". " + ("No strategy is clearly better. We keep the default because it keeps every "
                                     "passenger: a new passenger with a missing value cannot simply be dropped."
                                     if (spread <= noise).all() else
                                     "Some strategies differ by more than the fold-to-fold noise; see the table."))
        share = f"{meta['incomplete_share']:.1%} of passengers" if meta else "Some passengers"
        st.markdown(f"**Owner: Member 1.** {share} have a missing arrival delay or a rating of 0 (N/A). Each way of "
                    f"filling these gaps is scored with the same {K}-fold cross-validation on a "
                    f"{CFG['study_rows']:,}-row sample. Two model types are used: KNN, which is sensitive to filled-in "
                    "values because it measures distances, and XGBoost.")
        dropped = df.loc[df["rows_used"] < df["rows_used"].max(), "rows_used"]
        if len(dropped):
            ui.note(f"<b>Drop incomplete rows</b> is scored on {int(dropped.iloc[0]):,} rows instead of "
                    f"{int(df['rows_used'].max()):,}, so its score cannot be compared directly with the others.", warn=True)
        for fam, d in df.groupby("model_family", sort=False):
            st.markdown(f"#### {fam}")
            st.altair_chart(metric_dots(d.assign(model=d["strategy"]), "F1", height_per=30, color="single"),
                            width="stretch")
        st.caption(DOTS_NOTE + " Each model type has its own axis: compare strategies within a chart, not across charts.")
        ui.table(localise(df[["model_family", "strategy", "rows_used", *ui.METRICS, "F1_std"]]),
                 fmt={**{c: "{:.4f}" for c in [*ui.METRICS, "F1 spread (std)"]}, "Rows used": "{:,.0f}"},
                 muted=["Model type"])

with tabs[2]:
    df, mi = load("cv_features.csv"), load("feature_mi.csv")
    if df is None:
        missing("features")
    else:
        full = df[df["model"].str.startswith("All")].iloc[0]
        topk = df[df["model"].str.startswith("Top")]
        ties = topk[topk["F1"] >= full["F1"] - full["F1_std"]]
        conclusion(f"Using all {full['model'].split()[1]} features gives F1 {full['F1']:.4f}. "
                   + (f"The smallest set within one std of that is <b>{ties.iloc[0]['model']}</b>"
                      if len(ties) else "Every smaller set ranked by mutual information scores lower")
                   + "; smaller sets lose accuracy, and dropping the derived or demographic features costs a little. "
                     "We keep all features: removing some gains nothing, and the full set feeds the explanations "
                     "on Why the model decides.")
        st.markdown(f"A shared experiment on a {CFG['study_rows']:,}-row sample, using XGBoost with default "
                    f"settings and {K}-fold cross-validation. Features are picked inside each fold, so the choice "
                    "never sees the rows it is scored on.")
        a, b = st.columns(2)
        with a:
            st.markdown("#### Which features say most about satisfaction?")
            mi = mi.assign(feature=mi["feature"].map(lambda f: ui.FEATURE_LABELS.get(f, f)))
            st.altair_chart(ui.themed(alt.Chart(mi.head(25)).mark_bar(cornerRadiusEnd=3, height=10, color=ui.ACCENT).encode(
                x=alt.X("mutual_info:Q", title="Mutual information with satisfaction (higher = more useful)"),
                y=alt.Y("feature:N", sort="-x", title=None)).properties(height=420)), width="stretch")
            st.caption("Mutual information measures how much a feature tells us about satisfaction. Yes/no flags, "
                       "cabin level, the unrated count and the 1-5 ratings are treated as categories. Age, distance, "
                       "delays and the average service rating are treated as numbers.")
        with b:
            st.markdown("#### Does dropping features help? (XGBoost)")
            st.altair_chart(metric_dots(df, color="single"), width="stretch")
            st.caption(DOTS_NOTE)

with tabs[3]:
    trials, params = load("tuning_trials.csv"), load("tuned_params_table.csv")
    if trials is None:
        missing("tune")
    else:
        tuning_tab(trials, params)

with tabs[4]:
    final, partA = load("cv_final.csv"), load("cv_partA.csv")
    if final is None:
        missing("final")
    else:
        names = {"knn": "1. Bagging-KNN (tuned)", "svm": "2. Bagging-SVM (tuned)", "mlp": "3. Seed-bagged MLP (tuned)",
                 "xgb": "4. XGBoost (tuned)"}
        final = final.assign(model=final["model"].replace(names))
        df = focus(pd.concat([d for d in [partA, final] if d is not None], ignore_index=True))
        # best variant per member and its gain over the member's Part A single model
        best_lines = []
        for o in [o for o in OWNERS if view in (None, "All", o)]:
            d = df[df["owner"] == o]
            if d.empty:
                continue
            top = d.loc[d["F1"].idxmax()]
            base = d[d["stage"] == "Part A - base"]
            gain = f" ({pts(top['F1'] - base.iloc[0]['F1'])} vs {short(base.iloc[0]['model'])})" if len(base) else ""
            best_lines.append(f"{o}: {short(top['model'])} F1 {top['F1']:.4f}{gain}")
        conclusion("Best version per member (cross-validation F1): " + "; ".join(best_lines) + ".")
        st.markdown(f"Part B: each member's model goes from default → tuned → an advanced technique. All are scored "
                    f"with the same {K}-fold cross-validation on all {N_TRAIN:,} training rows.")
        # a tuned row identical to an advanced row is the same model (tuning already picked that technique)
        same = []
        for _, r in df[df["stage"] == "Part B - tuned"].iterrows():
            twin = df[(df["owner"] == r["owner"]) & (df["stage"] == "Part B - advanced")
                      & (df["F1"].round(6) == round(r["F1"], 6)) & (df["ROC-AUC"].round(6) == round(r["ROC-AUC"], 6))]
            if len(twin):
                same.append(f"<b>{r['model']}</b> and <b>{twin.iloc[0]['model']}</b>")
        if same:
            ui.note(" · ".join(same) + " are the same model: tuning had already switched that technique on, so both "
                                      "rows have the same scores.")
        st.altair_chart(metric_dots(df), width="stretch")
        st.caption(DOTS_NOTE)
        ui.table(localise(df[["model", "owner", "stage", *ui.METRICS, "F1_std", "fit_s"]]
                          .sort_values(["owner", "F1"], ascending=[True, False])),
                 fmt={**{c: "{:.4f}" for c in [*ui.METRICS, "F1 spread (std)"]}, "Training time (s)": "{:.1f}"},
                 best=ui.METRICS, muted=["Owner", "Stage"])

with tabs[5]:
    t52, ci = load("stat_5x2cv.csv"), load("stat_bootstrap.csv")
    preds = ui.load_test_predictions()
    y = preds["y_true"].to_numpy()
    members = [k for k in KEY_OWNER if k in preds]
    pairs = [(a, b) for a, b in combinations(members, 2)] + [(k, "rule") for k in members]

    def in_focus(a, b):
        """Pair involves the member chosen in Focus (always true for All)."""
        return view in (None, "All") or view in (KEY_OWNER.get(a), KEY_OWNER.get(b))

    mc = pd.DataFrame([{"_a": a, "_b": b, "A": ui.mname(a), "B": ui.mname(b), **mcnemar(y, preds[a], preds[b])}
                       for a, b in pairs])
    # Bonferroni: with m tests at 5%, each p-value is multiplied by m to keep the overall false-alarm rate at 5%.
    # m counts every test run, so it is applied before Focus hides some rows.
    n_tests = len(mc)
    mc["p_bonf"] = (mc["p_value"] * n_tests).clip(upper=1)
    mc["verdict"] = mc["p_bonf"].map(lambda p: "significant" if p < 0.05 else "not significant")
    mc = mc[[in_focus(a, b) for a, b in zip(mc["_a"], mc["_b"])]].drop(columns=["_a", "_b"])
    head = mc[(mc["A"] == ui.mname("mlp")) & (mc["B"] == ui.mname("xgb"))]
    beats = mc[mc["B"] == ui.mname("rule")]
    if len(head):
        h = head.iloc[0]
        tie = h["p_bonf"] >= 0.05
        conclusion(f"On the test set, MLP Ensemble and XGBoost are "
                   f"{'statistically tied' if tie else 'significantly different'} (McNemar p = {h['p_value']:.2g}, "
                   f"{h['p_bonf']:.2g} after Bonferroni). They disagree on "
                   f"{h['only_A_right'] + h['only_B_right']:,} passengers: MLP Ensemble alone is right on "
                   f"{h['only_A_right']}, XGBoost alone on {h['only_B_right']}. "
                   + ("Every member beats the business-rule baseline." if (beats["verdict"] == "significant").all() else ""))
    st.markdown("#### Do two models really differ on the test set?")
    st.markdown("The McNemar test checks if two models really differ on the same passengers. It looks only at "
                f"passengers where exactly one of the two is right. We run {n_tests} tests, so each p-value is "
                f"multiplied by {n_tests} (Bonferroni) to keep the chance of a false 'significant' at 5%.")
    ui.table(localise(mc), fmt={"Chi-square": "{:.1f}", "p-value": "{:.2g}", "p (Bonferroni)": "{:.2g}"})
    if t52 is not None and len(t52):
        n52 = len(t52)
        t52 = t52.assign(p_bonf=(t52["p_value"] * n52).clip(upper=1))
        best_a = t52.iloc[0]["A"]
        t52 = t52[[in_focus(a, b) for a, b in zip(t52["A"], t52["B"])]]
        st.markdown("#### Does the gap hold on fresh splits of the training data? (5x2cv t-test, F1)")
        st.markdown(f"Model A is the best member in {K}-fold cross-validation ({ui.mname(best_a)}). Dietterich's "
                    f"5x2cv t-test compares it with each other member and the business rule on a "
                    f"{CFG['study_rows']:,}-row sample of the training data, split in half 5 times (5 repeats × "
                    f"2 folds). p-values are Bonferroni-adjusted (× {n52}).")
        ui.table(localise(t52.assign(A=t52["A"].map(ui.mname), B=t52["B"].map(ui.mname))),
                 fmt={"Mean F1 difference (A - B)": "{:+.4f}", "t": "{:.2f}", "p-value": "{:.3g}",
                      "p (Bonferroni)": "{:.3g}"})
    if ci is not None:
        st.markdown("#### How sure are we of each test-set score?")
        metric = st.selectbox("Metric", [m for m in ui.METRICS if m in set(ci["metric"])], key="ci_metric")
        # members only: the baselines sit far lower and would squash the narrow range the members differ in
        d = ci[(ci["metric"] == metric) & ci["model"].isin(focus_keys(members))].assign(
            model=lambda x: x["model"].map(ui.mname))
        order = d.sort_values("value", ascending=False)["model"].tolist()
        base = alt.Chart(d).encode(y=alt.Y("model:N", sort=order, title=None))
        st.altair_chart(ui.themed((base.mark_rule(strokeWidth=3, color=ui.ACCENT).encode(
            x=alt.X("lo:Q", scale=alt.Scale(zero=False), title=metric), x2="hi:Q")
            + base.mark_point(filled=True, size=80, color="#ffffff").encode(x="value:Q")).properties(height=260)),
            width="stretch")
        st.caption("Bootstrap 95% confidence intervals: the test set is re-sampled many times to see how far each "
                   "score could move. Overlapping lines mean the test set cannot tell those models apart on this "
                   "metric. The business-rule baseline is left out; the McNemar table above compares it.")

with tabs[6]:
    lc = load("learning_curves.csv")
    if lc is None:
        missing("analysis")
    else:
        lc = lc.copy()
        lc["owner"] = lc["model"].map(KEY_OWNER)
        if view not in (None, "All"):
            lc = lc[lc["owner"] == view]
        sizes = sorted(lc["train_size"].unique())
        lines, rises, gaps = [], {}, {}
        for m, d in lc.groupby("model"):
            d = d.set_index("train_size")
            rises[m] = d.loc[sizes[-1], "valid_f1"] - d.loc[sizes[-2], "valid_f1"]
            gaps[m] = d.loc[sizes[-1], "train_f1"] - d.loc[sizes[-1], "valid_f1"]
            lines.append(f"{ui.mname(m)}: validation F1 {pts(rises[m])} from {int(sizes[-2]):,} to "
                         f"{int(sizes[-1]):,} rows, gap between training and validation {gaps[m] * 100:.1f} pts")
        if lines:
            widest = max(gaps, key=gaps.get)
            conclusion("; ".join(lines) + ". " + ("Validation F1 is still rising at the largest size, so more data "
                                                  "would help. " if all(r > 0 for r in rises.values()) else "")
                       + f"{ui.mname(widest)} has the widest gap, a sign of mild over-fitting (variance): it fits "
                         "the training rows a bit too closely.")
        long = lc.melt(["model", "owner", "train_size"], ["train_f1", "valid_f1"], var_name="set", value_name="F1")
        long["set"] = long["set"].map({"train_f1": "Training", "valid_f1": "Validation"})
        ch = alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("train_size:Q", title="Training rows"), y=alt.Y("F1:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("owner:N", scale=alt.Scale(domain=OWNERS, range=[OWNER_COLORS[o] for o in OWNERS]),
                            legend=alt.Legend(orient="bottom", title=None)),
            strokeDash=alt.StrokeDash("set:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["model", "set", "train_size", alt.Tooltip("F1:Q", format=".4f")])
        st.altair_chart(ui.themed(ch.properties(height=360)), width="stretch")
        st.caption(f"A learning curve shows how the score changes as a model gets more training rows. Computed with "
                   f"3-fold cross-validation on a {CFG['study_rows']:,}-row sample, so the largest size here is "
                   f"{int(sizes[-1]):,} rows; the final models train on all {N_TRAIN:,}. A big gap between the "
                   "lines = over-fitting (variance). Both lines low = under-fitting (bias).")

with tabs[7]:
    rb = load("robustness.csv")
    if rb is None:
        missing("analysis")
    else:
        rb = rb[rb["model"].isin(focus_keys(list(KEY_OWNER)))]
        hidden = rb[rb["test"].str.startswith("Ratings hidden")]
        if len(hidden):
            lvl = sorted(hidden["level"].unique())[1]
            drop = (hidden[hidden["level"] == 0].set_index("model")["F1"]
                    - hidden[hidden["level"] == lvl].set_index("model")["F1"])
            noisy = rb[rb["test"].str.startswith("Gaussian")]
            nd = (noisy[noisy["level"] == 0].set_index("model")["F1"]
                  - noisy[noisy["level"] == noisy["level"].max()].set_index("model")["F1"])
            conclusion(f"Hiding {lvl:.0%} of ratings cuts F1 by {drop.min() * 100:.1f}-{drop.max() * 100:.1f} pts "
                       f"(least for {ui.mname(drop.idxmin())}). Adding random noise ({noisy['level'].max():g}× std) "
                       f"to age, distance and delays costs at most {nd.max() * 100:.1f} pts. So the models rely on "
                       "complete service ratings far more than on trip details.")
        st.markdown("We damage the inputs on purpose and watch F1 fall. Scored on 8,000 test-set passengers. "
                    "Hidden ratings are set to 0 (N/A), like a passenger who skips a question.")
        rb = rb.assign(model=rb["model"].map(ui.mname))
        titles = {"Gaussian": "Noise added (× the column's std)", "Ratings": "Share of ratings hidden"}
        for test in rb["test"].unique():
            st.markdown(f"#### {test}")
            d = rb[rb["test"] == test]
            fmt = "%" if test.startswith("Ratings") else ".2f"
            st.altair_chart(ui.themed(alt.Chart(d).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X("level:Q", title=titles[test.split()[0]], axis=alt.Axis(format=fmt)),
                y=alt.Y("F1:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("model:N", legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["model", "level", alt.Tooltip("F1:Q", format=".4f")]).properties(height=260)),
                width="stretch")
