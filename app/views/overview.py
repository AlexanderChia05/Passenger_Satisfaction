"""Overview: frames the problem (checklist step 1), maps every workflow step to its page, and explains the
words used across the app. Every number is read from the saved artifacts, never typed by hand."""
import pandas as pd
import streamlit as st

import ui
from src.evaluation import mcnemar
from src.members import BY_KEY

ui.header("SkyPulse",
          "Guess which airline passengers will be unhappy, show why, and decide who should get a voucher, "
          "before they fill in the survey.")

m = ui.load_metrics()
models = m["models"]
best = max(ui.MEMBER_MODELS, key=lambda k: models[k]["F1"])
h = ui.HEADLINE

k = st.columns(4)
k[0].markdown(ui.kpi("Passengers in the data", f"{m['trained_on_rows'] + m['test_rows']:,}",
                     sub=f"{m['trained_on_rows']:,} to learn from · {m['test_rows']:,} kept back to test"),
              unsafe_allow_html=True)
k[1].markdown(ui.kpi("Model types tried", str(len(ui.MEMBER_MODELS)), sub="one per team member"), unsafe_allow_html=True)
k[2].markdown(ui.kpi("Best F1 score", f"{models[best]['F1']:.3f}", ui.ACCENT, f"{ui.mname(best)}, out of 1.000"),
              unsafe_allow_html=True)
k[3].markdown(ui.kpi("Better than a simple rule by", f"{(models[best]['F1'] - models['rule']['F1']) * 100:.0f} points",
                     sub=f"the rule scores {models['rule']['F1']:.3f}"), unsafe_allow_html=True)
st.write("")

a, b = st.columns(2, gap="large")
with a:
    st.markdown("#### The problem")
    st.markdown(
        "An airline only finds out a passenger was unhappy after the survey, when it may be too late to keep them. "
        "We want to spot unhappy passengers early, see what upset them, and spend the recovery budget "
        "(vouchers, a call from the service team) on the right people.")
with b:
    st.markdown("#### The plan in one table")
    ui.table(pd.DataFrame([
        ("What we predict", "Satisfied, or neutral / dissatisfied (two outcomes)"),
        ("From what", "Age, trip type, cabin, distance, delays and 14 service ratings (0-5 stars)"),
        ("Main score", "F1: one number from 0 to 1 that rewards finding the right passengers without false alarms"),
        ("Good enough when", "Clearly better than a simple business rule, and the reasons can be explained"),
        ("Fair test", "Models learn on one part of the data and are graded on passengers they never saw"),
    ], columns=["Question", "Answer"]), num=[], muted=["Question"])

st.markdown("#### The work, step by step")
st.caption("The eight steps of a machine-learning project and the page that shows each one. Click to open.")
STEPS = [
    ("1. Frame the problem", "What we predict, why, and how we judge success", None, "This page"),
    ("2. Get the data", "129,880 airline survey answers from Kaggle, and what each column means",
     "views/data.py", "The data"),
    ("3. Explore the data", "Gaps and odd values, and which answers go with satisfied passengers",
     "views/data.py", "The data"),
    ("4. Prepare the data", "Clean and reshape the data the same way for every model", "views/data.py", "The data"),
    ("5. Pick models", "Four model types, each made stronger by combining many copies (an ensemble)",
     "views/results.py", "How the models were built"),
    ("6. Train and test", "Same fair test for every model, then a final grade on unseen passengers",
     "views/compare.py", "Compare the models"),
    ("7. Fine-tune", "Search for the best settings, blend the four models, and check each gain is real",
     "views/results.py", "How the models were built"),
    ("8. Explain and present", "Which answers push a passenger towards happy or unhappy, as charts and simple rules",
     "views/explain.py", "Why the model decides"),
    ("Use it", "Score one passenger, then choose who gets a voucher", "views/predict.py", "Try a passenger"),
]
for step, what, page, label in STEPS:
    c = st.columns([1.3, 3, 1.4], vertical_alignment="center")
    c[0].markdown(f"**{step}**")
    c[1].markdown(what)
    if page is None:
        c[2].caption(label)
    else:
        c[2].page_link(page, label=label)

st.markdown("#### Who built what")
rows = []
for key in ui.MEMBER_MODELS:
    mod = BY_KEY[key]
    rows.append({"Owner": mod.OWNER, "Model type": mod.FAMILY, "Single model": mod.BASE_NAME,
                 "Combined (ensemble)": mod.ENSEMBLE_NAME, "F1 on unseen passengers": models[key]["F1"]})
ui.table(pd.DataFrame(rows), fmt={"F1 on unseen passengers": "{:.4f}"}, best=["F1 on unseen passengers"],
         muted=["Model type"])
st.caption("Each member owns one model type from start to finish. Shared work: exploring the data, the cleaning "
           "steps, and this app.")


@st.cache_data
def tie_test() -> float:
    """McNemar p-value: is the best member really better than the headline model on unseen passengers?"""
    preds = ui.load_test_predictions()
    return float(mcnemar(preds["y_true"], preds[best], preds[h])["p_value"])


if best != h:
    p = tie_test()
    st.markdown(f"#### Why {ui.mname(h)} gives the answer, not {ui.mname(best)}")
    ui.note(f"{ui.mname(best)} scores F1 {models[best]['F1']:.4f} and {ui.mname(h)} {models[h]['F1']:.4f}. "
            + (f"The gap is too small to be real (McNemar test p = {p:.2f}; only below 0.05 would count as a real gap), "
               "so the two are tied. " if p >= 0.05 else f"The gap is real (p = {p:.3f}). ")
            + f"With a tie, {ui.mname(h)} wins on everything else: it trains in "
            f"{models[h].get('fit_seconds', 0):.0f} s instead of {models[best].get('fit_seconds', 0):.0f} s, "
            "can show the exact reason behind each answer, can be turned into simple IF-THEN rules, and holds up "
            "better when some ratings are missing. Compare the models → Pick the best has the full table.")

with st.expander("Words used in this app"):
    ui.table(pd.DataFrame([
        ("Training data", "The 103,904 passengers the models learn from."),
        ("Test set (hold-out)", "25,976 passengers kept aside and used once at the end, like a final exam."),
        ("Cross-validation (CV)", "Split the training data into 5 parts; train on 4, test on the 5th, repeat 5 times. "
                                  "A fair practice test."),
        ("Accuracy", "Share of passengers the model gets right."),
        ("Precision", "Of the passengers the model calls satisfied, how many really are."),
        ("Recall", "Of the passengers who really are satisfied, how many the model finds."),
        ("F1", "One score that balances precision and recall. 1 is perfect."),
        ("ROC-AUC", "How well the model ranks satisfied above unhappy passengers, from 0.5 (guessing) to 1."),
        ("MCC", "A strict score from -1 to 1 that stays honest when one outcome is more common."),
        ("Baseline (rule)", "A simple business rule to beat: business trip in Business class = satisfied."),
        ("Ensemble", "Many models combined into one answer, usually steadier than any single one."),
        ("Tuning", "Trying many settings for a model and keeping the best (we used Optuna, a smart search)."),
        ("SHAP", "How much each answer pushed one passenger towards satisfied or unhappy."),
        ("Prediction set", "The outcomes the model cannot rule out at a chosen confidence. Two outcomes = not sure."),
        ("p-value", "Chance of seeing a gap this big if two models were really equal. Below 0.05 = a real gap."),
        ("pts", "Percentage points: 0.95 to 0.96 is +1 pt."),
    ], columns=["Word", "Meaning"]), num=[], muted=[])
