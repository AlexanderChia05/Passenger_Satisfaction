"""How It Works: the problem statement and how the system turns survey answers into a prediction.
Every number is read from the saved artifacts, never typed by hand."""
import pandas as pd
import streamlit as st

import ui
from src.members import BY_KEY

ui.header("How It Works", "The problem we solve, and how SkyPulse goes from survey answers to a prediction.")

m = ui.load_metrics()
models = m["models"]
h = ui.HEADLINE
n_all = m["trained_on_rows"] + m["test_rows"]

st.markdown("#### Problem statement")
ui.note(
    "An airline only learns that a passenger was unhappy after the trip, often when it is too late to win them "
    "back. Reading every survey by hand does not scale, and a simple rule of thumb misses many unhappy "
    "passengers. <b>Goal:</b> predict whether a passenger is <b>satisfied</b> or <b>neutral / dissatisfied</b> "
    "from their trip details and service ratings, explain which services drove that answer, and do clearly "
    f"better than a simple business rule (F1 {models['rule']['F1']:.3f}).")

a, b = st.columns(2, gap="large")
with a:
    ui.table(pd.DataFrame([
        ("Task", "Binary classification: satisfied vs neutral / dissatisfied"),
        ("Data", f"{n_all:,} airline survey answers (Kaggle): {m['trained_on_rows']:,} to learn from, "
                 f"{m['test_rows']:,} kept back to test"),
        ("Inputs", "Age, gender, customer type, trip type, cabin, distance, delays and 14 service ratings (0-5)"),
        ("Success", "Beat the business rule on unseen passengers, and explain every answer"),
    ], columns=["Item", "Answer"]), num=[], muted=["Item"])
with b:
    k = st.columns(2)
    k[0].markdown(ui.kpi(f"{ui.mname(h)} F1", f"{models[h]['F1']:.3f}", ui.ACCENT, "on unseen passengers"),
                  unsafe_allow_html=True)
    k[1].markdown(ui.kpi("Business rule F1", f"{models['rule']['F1']:.3f}", sub="the floor to beat"),
                  unsafe_allow_html=True)

st.markdown("#### How the system works")
STEPS = [
    ("1", "Survey data", "Clean the answers: missing arrival delay = departure delay, a 0 rating means 'not rated' (filled with the "
                    "median, and the gaps counted), categories encoded."),
    ("2", "Four model types", "KNN, SVM, MLP and decision tree, each grown into an ensemble (XGBoost for the tree)."),
    ("3", "Tune and pick", "Optuna searches settings; 5-fold cross-validation picks the best version of each."),
    ("4", "Final exam", "All models are graded once on the test passengers they never saw."),
    ("5", "Serve and explain", f"{ui.mname(h)} scores a passenger on Showcase, with SHAP reasons and a "
                               "confidence check."),
]
cols = st.columns(len(STEPS))
for col, (n, title, text) in zip(cols, STEPS):
    col.markdown(f'<div class="note"><b>{n} · {title}</b><br>{text}</div>', unsafe_allow_html=True)

st.markdown("#### Where to see each step")
for title, page, what in [
    ("Showcase", "views/predict.py", "Describe one passenger and see every model's answer and why."),
    ("Model Building", "views/results.py", "Default → ensemble → tuned per model, missing-value handling, tuning and learning curves."),
    ("Model Comparison", "views/compare.py", "Test-set leaderboard and final pick, mistakes, head to head, robustness and fairness."),
    ("Why It Decides", "views/explain.py", "Which ratings matter most, by passenger group, as IF-THEN rules."),
]:
    c = st.columns([1.2, 4], vertical_alignment="center")
    c[0].page_link(page, label=title)
    c[1].markdown(what)

st.markdown("#### The four models")
ui.table(pd.DataFrame([{"Model": ui.mname(k), "Type": BY_KEY[k].FAMILY, "Single model": BY_KEY[k].BASE_NAME,
                        "Ensemble": BY_KEY[k].ENSEMBLE_NAME, "Test F1": models[k]["F1"]}
                       for k in ui.MEMBER_MODELS]),
         fmt={"Test F1": "{:.4f}"}, best=["Test F1"], muted=["Type"])

with st.expander("Words used in this app"):
    ui.table(pd.DataFrame([
        ("Test set (hold-out)", f"{m['test_rows']:,} passengers kept aside and used once at the end, like a final exam."),
        ("Cross-validation (CV)", "Split the training data into 5 parts; train on 4, test on the 5th, repeat 5 times."),
        ("Accuracy", "Share of passengers the model gets right."),
        ("Precision", "Of the passengers the model calls satisfied, how many really are."),
        ("Recall", "Of the passengers who really are satisfied, how many the model finds."),
        ("F1", "One score that balances precision and recall. 1 is perfect."),
        ("ROC-AUC", "Pick one satisfied and one unhappy passenger: the chance the model ranks the satisfied one "
                    "higher. 0.5 = guessing, 1 = perfect."),
        ("MCC", "A strict score from -1 to 1 that counts all four outcomes, so it stays honest when one class is "
                "more common."),
        ("Baseline (rule)", "A simple business rule to beat: business trip in Business class = satisfied."),
        ("Ensemble", "Many models combined into one answer, usually steadier than any single one."),
        ("SHAP", "How much each answer pushed one passenger towards satisfied or unhappy."),
    ], columns=["Word", "Meaning"]), num=[], muted=[])
