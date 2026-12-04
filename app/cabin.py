"""3D cabin view: an original cut-away wide-body aircraft drawn with three.js (WebGL).

The view is a Streamlit custom component (frontend in app/cabin3d/index.html). Its iframe stays mounted
across reruns, so changing the cabin class or the passenger does not reload the scene: the camera flies to
the new cabin, seat colours cross-fade and the pin glides to the new seat. Drag to orbit, right-drag or
Shift-drag to move, scroll or the +/- buttons to zoom. The seat layout is computed here in Python (so the
seat chosen by `pick_seat` is always a real seat) and sent to the browser as JSON.
"""
import hashlib
from pathlib import Path

import streamlit.components.v1 as components

CABIN_WIDTH = 5.9           # usable floor width across the seats (scene units ~ metres)
L = 47.6                    # length of the straight cabin section (nose at x=0, tail at x=L)

# rows, seat letters, seats per block (aisles between blocks), seat size, pitch, where the cabin starts,
# and the camera distance used when the cabin is selected
CABINS = {
    "Business": {"rows": list(range(11, 20)), "letters": "ADGK", "blocks": [1, 2, 1],
                 "w": 0.95, "d": 0.95, "pitch": 1.45, "x0": 1.8, "color": "#c9a46a", "zoom": 21},
    "Eco Plus": {"rows": list(range(30, 34)), "letters": "ACDEFGHK", "blocks": [2, 4, 2],
                 "w": 0.62, "d": 0.62, "pitch": 1.05, "x0": 16.8, "color": "#7fb3d5", "zoom": 16},
    "Eco": {"rows": list(range(40, 49)) + list(range(53, 70)), "letters": "ABCDEGHJK", "blocks": [3, 3, 3],
            "w": 0.54, "d": 0.55, "pitch": 0.86, "x0": 22.6, "color": "#5d8a7a", "zoom": 31,
            "gap_after": 48, "gap": 1.4},   # mid-cabin galley in economy
}
LABELS = {"Business": "Business", "Eco Plus": "Premium Economy", "Eco": "Economy"}

_component = components.declare_component("cabin3d", path=str(Path(__file__).parent / "cabin3d"))


def _layout() -> dict:
    """Seat positions for every cabin plus cabin extents, aisles and galley blocks, in scene units."""
    seats, cabins, services = [], {}, []
    for cls, cfg in CABINS.items():
        w, n = cfg["w"], sum(cfg["blocks"])
        aisle = (CABIN_WIDTH - n * w) / (len(cfg["blocks"]) - 1)
        zs, aisles, z = [], [], -CABIN_WIDTH / 2
        for b, count in enumerate(cfg["blocks"]):
            for _ in range(count):
                zs.append(z + w / 2)
                z += w
            if b < len(cfg["blocks"]) - 1:
                aisles.append(round(z + aisle / 2, 3))
            z += aisle
        x = cfg["x0"]
        for row in cfg["rows"]:
            for i, (letter, z) in enumerate(zip(cfg["letters"], zs)):
                # business suites are angled toward their aisle (herringbone)
                yaw = (0.45 if i % 2 == 0 else -0.45) if cls == "Business" else 0.0
                seats.append({"id": f"{row}{letter}", "cls": cls, "x": round(x + cfg["pitch"] / 2, 3),
                              "z": round(z, 3), "w": w, "d": cfg["d"], "yaw": yaw})
            x += cfg["pitch"]
            if row == cfg.get("gap_after"):
                services.append([round(x + 0.1, 2), round(x + cfg["gap"] - 0.1, 2)])
                x += cfg["gap"]
        cabins[cls] = {"x0": cfg["x0"], "x1": round(x, 2), "color": cfg["color"], "zoom": cfg["zoom"], "aisles": aisles}
    order = list(CABINS)
    services.insert(0, [0.3, cabins[order[0]]["x0"] - 0.3])   # first block = cockpit-side galley
    for a, b in zip(order, order[1:]):
        services.append([cabins[a]["x1"] + 0.3, cabins[b]["x0"] - 0.3])
    services.append([cabins[order[-1]]["x1"] + 0.2, L - 0.2])
    return {"seats": seats, "cabins": cabins, "services": services, "L": L}


LAYOUT = _layout()


def pick_seat(cls: str, passenger_key: str) -> str:
    """Deterministic seat per passenger so the same inputs land on the same seat."""
    cfg = CABINS[cls]
    h = int(hashlib.md5(passenger_key.encode()).hexdigest(), 16)
    return f"{cfg['rows'][h % len(cfg['rows'])]}{cfg['letters'][(h // 7) % len(cfg['letters'])]}"


def render(selected: str, seat: str, verdict_good: bool, p: float, cabin_rates: dict):
    """3D cabin view that flies to the chosen class and colours the passenger's seat by verdict."""
    _component(layout=LAYOUT, sel=selected, seat=seat, verdictColor="#4cc38a" if verdict_good else "#e8675d",
               p=round(float(p), 4), labels=LABELS, rates={c: cabin_rates.get(c) for c in CABINS},
               key="cabin3d", default=None)
