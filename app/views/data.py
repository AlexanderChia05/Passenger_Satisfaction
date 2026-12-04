"""The data: the data-understanding and data-preparation stages of the workflow (CRISP-DM),
shown before any model. Live figures come from data/raw; the heavier tables come from `python eda.py`."""
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui
from ui import C
from src.features import load_raw

EDA = Path(__file__).resolve().parents[2] / "reports" / "eda"

ui.header("The data",
          "What the survey data looks like, what is wrong with it, and how we cleaned it before training any model.")

MEANING = {
    "Gender": "Passenger gender", "Customer Type": "Loyal (regular) or disloyal customer",
    "Age": "Age in years", "Type of Travel": "Business or personal trip", "Class": "Eco, Eco Plus or Business",
    "Flight Distance": "Trip length in miles", "Departure Delay in Minutes": "Minutes late leaving the gate",
    "Arrival Delay in Minutes": "Minutes late arriving", "satisfaction": "What we predict: satisfied, or neutral or dissatisfied",
}
DELAYS = ["Departure Delay in Minutes", "Arrival Delay in Minutes"]


@st.cache_data(show_spinner="Reading the survey data...")
def raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and test survey rows with a 0/1 target column `y`."""
    tr, te = load_raw("train"), load_raw("test")
    return (tr.assign(y=(tr[C.TARGET] == C.POSITIVE_LABEL).astype(int)),
            te.assign(y=(te[C.TARGET] == C.POSITIVE_LABEL).astype(int)))


def eda(name: str):
    """One table written by eda.py, or None if it has not been run."""
    path = EDA / name
    return pd.read_csv(path, index_col=0 if name != "13_train_test_psi.csv" else None) if path.exists() else None


def conclusion(text: str):
    ui.note(f"<b>In short.</b> {text}")


try:
    train, test = raw()
except (FileNotFoundError, ValueError) as exc:
    ui.note(str(exc), warn=True)
    st.stop()
base_rate = train["y"].mean()

k = st.columns(4)
k[0].markdown(ui.kpi("Training passengers", f"{len(train):,}", sub="used to build and tune the models"),
              unsafe_allow_html=True)
k[1].markdown(ui.kpi("Test passengers", f"{len(test):,}", sub="official Kaggle test set, used once at the end"),
              unsafe_allow_html=True)
k[2].markdown(ui.kpi("Input columns", str(len(C.FEATURE_COLS)),
                     sub=f"{len(C.CAT_COLS) + 1} categories · {len(C.NUM_COLS)} numbers · {len(C.RATING_COLS)} ratings"),
              unsafe_allow_html=True)
k[3].markdown(ui.kpi("Satisfied", f"{base_rate:.1%}", ui.ACCENT, f"test set {test['y'].mean():.1%}"),
              unsafe_allow_html=True)
st.write("")

tab_dict, tab_quality, tab_target, tab_rel, tab_drift, tab_prep = st.tabs(
    ["The columns", "Data problems", "What goes with satisfaction", "Links between inputs", "Train vs test",
     "Cleaning steps"])

with tab_dict:
    dup = int(train.duplicated(subset=C.FEATURE_COLS + [C.TARGET]).sum())
    conclusion(f"Each row is one surveyed passenger: {len(C.FEATURE_COLS)} inputs and one yes/no answer. {dup} rows are "
               f"exact copies. {base_rate:.0%} are satisfied, so the two groups are a little uneven. That is why models "
               "are judged on F1 (a score that balances missed passengers and false alarms), ROC-AUC and MCC, not just "
               "accuracy. Each cross-validation fold keeps the same satisfied share.")
    rows = []
    for col in C.FEATURE_COLS + [C.TARGET]:
        role = ("target (to predict)" if col == C.TARGET else "service rating 0-5" if col in C.RATING_COLS
                else "numeric" if col in C.NUM_COLS else "categorical")
        values = (", ".join(sorted(train[col].astype(str).unique())) if train[col].nunique() <= 3
                  else f"{train[col].min():,.0f} to {train[col].max():,.0f}")
        rows.append({"Column": col, "Role": role, "Meaning": MEANING.get(col, "Survey score, 0 = not applicable"),
                     "Values": values, "Unique": int(train[col].nunique())})
    ui.table(pd.DataFrame(rows), muted=["Role", "Values"])
    st.caption("Removed before modelling: `Unnamed: 0` and `id` (row numbers with no meaning). "
               "No passenger id appears in both the training and test files.")

with tab_quality:
    zero = (train[C.RATING_COLS] == 0).mean().sort_values(ascending=False)
    any_zero = float((train[C.RATING_COLS] == 0).any(axis=1).mean())
    nan_arr = int(train["Arrival Delay in Minutes"].isna().sum())
    wifi0 = train.loc[train["Inflight wifi service"] == 0, "y"].mean()
    conclusion(f"Only {nan_arr} training rows ({nan_arr / len(train):.2%}) have a truly empty value, all in arrival "
               f"delay. The bigger problem is hidden. A rating of 0 means 'not applicable', not 'very bad', and "
               f"{any_zero:.1%} of passengers have at least one. These zeros still carry a signal: with wifi = 0, "
               f"{wifi0:.1%} are satisfied vs {base_rate:.0%} overall. So we treat 0 as missing and count it, "
               "instead of averaging it in as a score.")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("#### Hidden gaps: how often each rating is 0")
        z = zero.rename_axis("rating").reset_index(name="share")
        st.altair_chart(ui.themed(alt.Chart(z).mark_bar(cornerRadiusEnd=3, height=14, color=ui.ACCENT).encode(
            x=alt.X("share:Q", axis=alt.Axis(format="%"), title="Passengers who answered 0"),
            y=alt.Y("rating:N", sort="-x", title=None),
            tooltip=["rating", alt.Tooltip("share:Q", format=".2%")]).properties(height=360)), width="stretch")
    with b:
        st.markdown("#### Extreme values (outliers)")
        out = []
        for col in C.NUM_COLS:
            v = train[col].dropna()
            q1, q3 = v.quantile([.25, .75])
            hi = q3 + 1.5 * (q3 - q1)
            out.append({"Feature": col, "Median": float(v.median()), "Max": float(v.max()),
                        "Skew": float(v.skew()), "Above the limit": float((v > hi).mean())})
        ui.table(pd.DataFrame(out), fmt={"Median": "{:,.0f}", "Max": "{:,.0f}", "Skew": "{:.2f}",
                                         "Above the limit": "{:.1%}"})
        long_delay = train.loc[train["Departure Delay in Minutes"] > 180, "y"].mean()
        no_delay = train.loc[train["Departure Delay in Minutes"] == 0, "y"].mean()
        st.caption(f"The limit is 1.5 × IQR above the upper quartile (IQR = the spread of the middle half of values). "
                   f"Long delays are real, not typing errors: none are negative and all are possible. "
                   f"{long_delay:.0%} are satisfied after a 3-hour delay vs {no_delay:.0%} with none. We keep them. "
                   "A log transform (log1p, which squeezes large values) reduces their pull on KNN, SVM and MLP; "
                   "trees ignore scale.")

with tab_target:
    st.markdown("Left: how many passengers have each value, split by outcome. Right: the share satisfied at each "
                "value. The dashed line is the overall rate. Bars far from it mean the column helps tell the groups apart.")
    feat = st.selectbox("Column", C.CAT_COLS + [C.CLASS_COL] + C.RATING_COLS + C.NUM_COLS,
                        index=(C.CAT_COLS + [C.CLASS_COL] + C.RATING_COLS).index("Online boarding"))
    s = train[feat]
    if feat in DELAYS:
        grp = pd.cut(s.fillna(0), [-1, 0, 15, 60, 180, np.inf], labels=["0", "1-15", "16-60", "61-180", "180+"])
    elif feat in C.NUM_COLS:
        grp = pd.qcut(s, 8, duplicates="drop").map(lambda iv: f"{iv.left:,.0f}-{iv.right:,.0f}")
    elif feat == C.CLASS_COL:
        grp = s.map(lambda v: C.CABIN_NAMES.get(v, v))
    else:
        grp = s.astype(str).replace({"0": "N/A"}) if feat in C.RATING_COLS else s.astype(str)
    rate = train.groupby(grp, observed=True)["y"].agg(["mean", "size"]).reset_index(names="value")
    rate["value"] = rate["value"].astype(str)
    order = rate["value"].tolist()
    bars = alt.Chart(rate).mark_bar(cornerRadiusEnd=3, color=ui.ACCENT).encode(
        x=alt.X("value:N", sort=order, title=feat, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("mean:Q", title="Share satisfied", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("value:N", title=feat), alt.Tooltip("mean:Q", title="Satisfied", format=".1%"),
                 alt.Tooltip("size:Q", title="Passengers", format=",")])
    ref = alt.Chart(pd.DataFrame({"r": [base_rate]})).mark_rule(strokeDash=[4, 4], color=ui.TEXT2).encode(y="r:Q")
    # univariate view: passenger count per value, split by outcome (shape, skew and class mix in one chart)
    dist = train.groupby([grp, "y"], observed=True).size().reset_index(name="n")
    dist.columns = ["value", "y", "n"]
    dist["value"] = dist["value"].astype(str)
    dist["Outcome"] = dist["y"].map({1: "Satisfied", 0: "Neutral or dissatisfied"})
    counts = alt.Chart(dist).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("value:N", sort=order, title=feat, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("n:Q", title="Passengers", stack=True),
        color=alt.Color("Outcome:N", scale=alt.Scale(domain=["Satisfied", "Neutral or dissatisfied"],
                                                     range=[ui.GOOD, ui.MUTED]), legend=ui.bottom_legend()),
        tooltip=[alt.Tooltip("value:N", title=feat), "Outcome", alt.Tooltip("n:Q", title="Passengers", format=",")])
    a, b = st.columns(2, gap="large")
    a.altair_chart(ui.themed(counts.properties(height=300)), width="stretch")
    b.altair_chart(ui.themed((bars + ref).properties(height=300)), width="stretch")
    spread = rate["mean"].max() - rate["mean"].min()
    st.caption(f"{feat}: the share satisfied goes from {rate['mean'].min():.0%} to {rate['mean'].max():.0%} "
               f"({spread * 100:.0f} points) across {len(rate)} groups. The smallest group has "
               f"{int(rate['size'].min()):,} passengers.")

    st.markdown("#### Which ratings matter most for satisfaction?")
    lift = []
    for col in C.RATING_COLS:
        r = train[train[col] > 0].groupby(col)["y"].mean()
        lift.append({"Rating": col, "Satisfied at 1 star": r.get(1, np.nan), "Satisfied at 5 stars": r.get(5, np.nan),
                     "Gain (pts)": (r.get(5, np.nan) - r.get(1, np.nan)) * 100,
                     "Rises steadily": "yes" if r.is_monotonic_increasing else "no"})
    lift = pd.DataFrame(lift).sort_values("Gain (pts)", ascending=False)
    top = lift.iloc[0]
    conclusion(f"{top['Rating']} matters most: the share satisfied rises {top['Gain (pts)']:+.0f} points from 1 to 5 "
               "stars. Ratings marked 'no' do not rise steadily, so a straight-line score fits them badly. The tree, "
               "kernel and neural network models can bend to fit them.")
    ui.table(lift, fmt={"Satisfied at 1 star": "{:.0%}", "Satisfied at 5 stars": "{:.0%}", "Gain (pts)": "{:+.0f}"},
             signed=["Gain (pts)"], muted=["Rises steadily"])

with tab_rel:
    corr, mi = eda("10_correlation_spearman.csv"), eda("12_mutual_information.csv")
    if corr is None:
        ui.note("Run <code>python eda.py</code> to produce the correlation and mutual-information tables.", warn=True)
    else:
        cols = [c for c in corr.columns if c in C.NUM_COLS + C.RATING_COLS]
        cl = corr.loc[cols, cols].reset_index(names="a").melt("a", var_name="b", value_name="r")
        pairs = cl[cl["a"] < cl["b"]].assign(abs_r=lambda d: d["r"].abs()).nlargest(1, "abs_r").iloc[0]
        conclusion(f"The strongest pair is {pairs['a']} and {pairs['b']} (r = {pairs['r']:+.2f}). Ratings form groups "
                   "that move together: digital (wifi, online booking, online boarding) and comfort (seat, "
                   "entertainment, food, cleanliness). Apart from the two delays, no pair reaches 0.8, so all ratings "
                   "are kept; How the models were built → Feature selection tests dropping them. Spearman correlation "
                   "only sees links that rise or fall steadily. Mutual information also catches curved links with "
                   "satisfaction.")
        a, b = st.columns([3, 2], gap="large")
        with a:
            st.markdown("#### Which inputs move together (Spearman correlation)")
            st.altair_chart(ui.themed(alt.Chart(cl).mark_rect().encode(
                x=alt.X("a:N", sort=cols, title=None, axis=alt.Axis(labelAngle=-45, labelLimit=140)),
                y=alt.Y("b:N", sort=cols, title=None, axis=alt.Axis(labelLimit=160)),
                color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, 0, 1], range=["#5ab0ff", "#1b212b", ui.ACCENT]),
                                legend=alt.Legend(orient="right", title="r", gradientLength=120)),
                tooltip=["a", "b", alt.Tooltip("r:Q", format="+.2f")]).properties(height=420)), width="stretch")
        with b:
            st.markdown("#### How much each input tells us about satisfaction (mutual information)")
            m = mi.iloc[:, 0].rename_axis("feature").reset_index(name="mi").sort_values("mi", ascending=False)
            st.altair_chart(ui.themed(alt.Chart(m).mark_bar(cornerRadiusEnd=3, height=10, color=ui.ACCENT).encode(
                x=alt.X("mi:Q", title="Mutual information (nats)"), y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=["feature", alt.Tooltip("mi:Q", format=".3f")]).properties(height=420)), width="stretch")

with tab_drift:
    psi = eda("13_train_test_psi.csv")
    if psi is None:
        ui.note("Run <code>python eda.py</code> to produce the drift table.", warn=True)
    else:
        worst = psi.sort_values("PSI", ascending=False).iloc[0]
        conclusion(f"PSI (how much a column's spread changed between two data sets) compares each column in the "
                   f"training and test files. The largest is {worst['feature']} at {worst['PSI']:.4f}, far below the "
                   "0.1 'watch' level. So the test set comes from the same kind of passengers, and its scores can be "
                   "trusted. New survey batches should be checked the same way for drift.")
        st.altair_chart(ui.themed(alt.Chart(psi).mark_bar(cornerRadiusEnd=3, height=10, color=ui.ACCENT).encode(
            x=alt.X("PSI:Q", title="PSI (0.1 = watch, 0.25 = act)", scale=alt.Scale(domain=[0, 0.12])),
            y=alt.Y("feature:N", sort="-x", title=None),
            tooltip=["feature", alt.Tooltip("PSI:Q", format=".5f"), "status"]).properties(height=420)
            + alt.Chart(pd.DataFrame({"x": [0.1]})).mark_rule(strokeDash=[4, 4], color=ui.BAD).encode(x="x:Q")),
            width="stretch")

with tab_prep:
    conclusion("Seven steps turn a raw survey row into model input. Steps 2-7 sit inside one scikit-learn pipeline "
               "(<code>AirlineFeatures</code> → scaler → model), so there is no data leakage (test information "
               "sneaking into training). Medians and scales are learned from the training fold only, and re-learned "
               "in every cross-validation fold. The test file is never used to fit anything.")
    st.markdown("#### How a raw survey row becomes model input")
    steps = pd.DataFrame([
        ("1", "Drop row numbers", "Unnamed: 0, id", "No meaning; a model could memorise rows"),
        ("2", "Turn categories into numbers", "Gender, customer type, travel type → 0/1; class → 0, 1, 2 in order",
         "Class has a natural order (Eco < Eco Plus < Business)"),
        ("3", "Fill missing arrival delay", "Copy departure delay (r = 0.965)",
         "How the models were built → Missing values: all methods scored about the same, so the simplest "
         "leak-free one is kept"),
        ("4", "Rating 0 → missing", "Imputation: fill with the training-fold median; add n_unrated (count of 0s)",
         "0 means 'not applicable'; the count keeps its signal"),
        ("5", "Tame long tails", "Log transform (log1p) on both delays and distance",
         "Delays are very lopsided (skew about 6.7)"),
        ("6", "Add new columns", "delay_recovered, service_mean", "Time made up in the air; overall service level"),
        ("7", "Put numbers on one scale", "StandardScaler for KNN, SVM, MLP only",
         "These models compare distances or follow gradients, so scale matters; trees do not care"),
    ], columns=["Step", "What", "How", "Why"])
    ui.table(steps, muted=["Why"], num=[])
    summary = EDA / "eda_summary.md"
    if summary.exists():
        md = summary.read_text(encoding="utf-8").split("## Findings -> preprocessing decisions", 1)
        if len(md) == 2:
            lines = [ln for ln in md[1].splitlines() if ln.startswith("|") and not re.match(r"^\|[-| ]+\|$", ln)]
            rows = [[c.strip().replace("`", "") for c in ln.strip("|").split("|")] for ln in lines[1:]]
            st.markdown("#### What we found → what we did")
            ui.table(pd.DataFrame(rows, columns=["Finding", "Decision"]), num=[])
            st.caption("Made by `python eda.py`; every number in it is computed from the data.")
