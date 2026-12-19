"""Explain a recommendation by comparing the user's inputs with each crop's typical range.

"Typical range" = the middle 80% of that crop's rows in the training data
(10th to 90th percentile), so a few extreme rows do not stretch the range.
"""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "crop_data.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
LABELS = {
    "N": "Nitrogen (N)", "P": "Phosphorus (P)", "K": "Potassium (K)",
    "temperature": "Temperature (°C)", "humidity": "Humidity (%)",
    "ph": "Soil pH", "rainfall": "Rainfall (mm/month)",
}


def typical_ranges(path=DATA_PATH, low=0.10, high=0.90):
    """Return {crop: {feature: (low_value, high_value)}} from the training data."""
    df = pd.read_csv(path)
    out = {}
    for crop, grp in df.groupby("label"):
        out[crop] = {f: (float(grp[f].quantile(low)), float(grp[f].quantile(high))) for f in FEATURES}
    return out


def explain(inputs, crop, ranges):
    """Compare each input with the crop's typical range.

    Returns (rows, n_inside). Each row is a dict with feature, your value,
    typical range text and a status of "Within range", "Below range" or "Above range".
    """
    rows, inside = [], 0
    for f in FEATURES:
        lo, hi = ranges[crop][f]
        v = float(inputs[f])
        if v < lo:
            status = "Below range"
        elif v > hi:
            status = "Above range"
        else:
            status, inside = "Within range", inside + 1
        rows.append({
            "Input": LABELS[f],
            "Your value": round(v, 1),
            f"Typical for {crop.title()}": f"{lo:.1f} to {hi:.1f}",
            "Status": status,
        })
    return rows, inside
