"""What-if search: cost-aware counterfactuals for one passenger (the recovery steps in the PDF report)."""
import numpy as np
import pandas as pd

from . import config as C

# Default cost (RM) of raising a service by one star for ONE passenger.
# Illustrative numbers for the prototype; the airline would supply real ones.
DEFAULT_COSTS = {
    "Inflight wifi service": 6, "Departure/Arrival time convenient": 60, "Ease of Online booking": 2,
    "Gate location": 80, "Food and drink": 12, "Online boarding": 3, "Seat comfort": 45,
    "Inflight entertainment": 10, "On-board service": 15, "Leg room service": 70, "Baggage handling": 8,
    "Checkin service": 5, "Inflight service": 15, "Cleanliness": 7,
}


def counterfactual(predict_fn, X: pd.DataFrame, costs: dict, locked=(), target=0.6, max_steps=10):
    """Greedy search for the cheapest +1-star upgrades that lift P(satisfied) to `target`.

    Each step tries +1 on every unlocked service (< 5 stars) and keeps the one
    with the best probability gain per RM. Returns (steps, final_p) where each
    step = (service, from, to, cost, p_before, p_after).
    """
    if len(X) != 1:
        raise ValueError(f"counterfactual explains one passenger, got {len(X)} rows")
    if not 0 < target < 1:
        raise ValueError(f"target probability must be between 0 and 1, got {target}")
    cur = X.copy().reset_index(drop=True)
    p_now = float(predict_fn(cur)[0])
    steps = []
    for _ in range(max_steps):
        if p_now >= target:
            break
        cands = [s for s in C.RATING_COLS if s not in locked and int(cur.iloc[0][s]) < 5]
        if not cands:
            break
        trial = pd.concat([cur.assign(**{s: int(cur.iloc[0][s]) + 1}) for s in cands], ignore_index=True)
        gain = predict_fn(trial) - p_now
        score = gain / np.array([max(costs.get(s, 1), 0.01) for s in cands])
        best = int(np.argmax(score))
        if gain[best] <= 0:
            break
        s = cands[best]
        steps.append((s, int(cur.iloc[0][s]), int(cur.iloc[0][s]) + 1, costs.get(s, 0), p_now, p_now + float(gain[best])))
        cur = trial.iloc[[best]].reset_index(drop=True)
        p_now += float(gain[best])
    return steps, p_now
