"""Compare several ML models on the Agrisense crop dataset.

Run from the project folder:
    python src/compare_models.py

Prints a table of accuracy, precision, recall and F1 for every model, and saves
    models/model_comparison.csv   (the table)
    models/model_comparison.png   (a chart to show in a report or presentation)

This is a standalone demo for comparing models. The Streamlit app does not use it;
the app uses the Random Forest saved by src/train.py.

XGBoost is optional. If it is not installed it is skipped (pip install xgboost).
"""
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to a file; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "crop_data.csv"
OUT_DIR = ROOT / "models"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
APP_MODEL = "Random Forest"  # the model the Streamlit app actually uses
SEED = 42


def make_models(include_xgboost=True):
    """Models to compare. Distance- and margin-based ones get scaled features."""
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }
    if include_xgboost:
        try:
            from xgboost import XGBClassifier

            models["XGBoost"] = XGBClassifier(random_state=SEED, n_jobs=-1)
        except Exception:  # not installed, or not supported on this Python
            print("XGBoost not available, skipping it (optional: pip install xgboost)")
    return models


def compare(df, cv=5, include_xgboost=True, verbose=False):
    """Train every model on the same 80/20 split. Returns one row per model (fractions 0-1)."""
    X = df[FEATURES]
    y = LabelEncoder().fit_transform(df["label"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    rows = []
    for name, model in make_models(include_xgboost).items():
        if verbose:
            print(f"  training {name} ...", flush=True)
        scores = cross_val_score(model, X_train, y_train, cv=cv)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        seconds = time.perf_counter() - start
        pred = model.predict(X_test)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, pred, average="macro", zero_division=0
        )
        rows.append({
            "Model": name,
            "Test accuracy": accuracy_score(y_test, pred),
            "CV accuracy": scores.mean(),
            "CV std": scores.std(),
            "Precision": prec,
            "Recall": rec,
            "F1": f1,
            "Train time (s)": seconds,
        })

    results = pd.DataFrame(rows).sort_values("Test accuracy", ascending=False, ignore_index=True)
    results.attrs.update(n_train=len(X_train), n_test=len(X_test), cv=cv)
    return results


# ---------------------------------------------------------------- chart
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
TEST_COLOR, CV_COLOR = "#2a78d6", "#eb6834"  # blue, orange (checked for colorblind safety)


def plot(results, path, app_model=APP_MODEL):
    """Dot plot: one row per model, test accuracy and CV accuracy joined by a line.

    A dot plot is used instead of bars because the models all score 97-100%.
    Bars would have to start at 0 and look identical, or start higher and mislead.
    The axis start is stated in the subtitle.
    """
    d = results.sort_values("Test accuracy").reset_index(drop=True)  # best model ends up on top
    test = d["Test accuracy"].to_numpy() * 100
    cv_acc = d["CV accuracy"].to_numpy() * 100
    n = len(d)
    y = np.arange(n)
    lo = float(np.floor(min(test.min(), cv_acc.min()) - 1))
    step = 1 if (100 - lo) <= 8 else 2

    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    height = 0.55 * n + 2.4
    fig, ax = plt.subplots(figsize=(10, height), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.28, right=0.78, bottom=0.11, top=1 - 1.3 / height)

    ax.hlines(y, np.minimum(test, cv_acc), np.maximum(test, cv_acc),
              color=BASELINE, linewidth=2, zorder=2)
    test_dots = ax.scatter(test, y, s=95, color=TEST_COLOR, edgecolors=SURFACE, linewidths=2,
                           zorder=4, clip_on=False, label="Test accuracy")
    cv_dots = ax.scatter(cv_acc, y, s=95, color=CV_COLOR, edgecolors=SURFACE, linewidths=2,
                         zorder=3, clip_on=False, label="5-fold CV accuracy")

    ax.set_xlim(lo, 100)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks(np.arange(lo, 100.1, step))
    ax.set_xticklabels([f"{t:.0f}%" for t in np.arange(lo, 100.1, step)])
    ax.tick_params(axis="x", colors=MUTED, labelsize=9, length=0, pad=6)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.yaxis.grid(False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)

    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{m}  (used in app)" if m == app_model else m for m in d["Model"]],
        fontsize=10.5, color=INK,
    )
    for label in ax.get_yticklabels():
        if "(used in app)" in label.get_text():
            label.set_fontweight("bold")

    # Values in two aligned columns, so every number is readable without cluttering the dots.
    col = ax.get_yaxis_transform()  # x in axes fraction, y in data units
    for x, head, vals in ((1.12, "Test", test), (1.27, "5-fold CV", cv_acc)):
        ax.text(x, n - 0.4, head, transform=col, ha="right", va="bottom",
                fontsize=9, color=MUTED)
        for yi, v in zip(y, vals):
            ax.text(x, yi, f"{v:.1f}%", transform=col, ha="right", va="center",
                    fontsize=10.5, color=INK, fontvariant="normal")

    ax.legend(handles=[test_dots, cv_dots], loc="lower left", bbox_to_anchor=(0, 1.0),
              ncol=2, frameon=False,
              fontsize=9.5, labelcolor=INK2, handletextpad=0.3, columnspacing=1.6,
              borderaxespad=0.8)

    fig.text(0.02, 1 - 0.28 / height, "Crop recommendation: accuracy by model",
             fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 1 - 0.62 / height,
             f"Same 80/20 split ({results.attrs.get('n_train', '?'):,} train / "
             f"{results.attrs.get('n_test', '?'):,} test rows). CV = {results.attrs.get('cv', 5)}-fold "
             f"on the training rows. Axis starts at {lo:.0f}%, so gaps look larger than they are.",
             fontsize=9, color=INK2, va="top")

    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def print_table(results, app_model=APP_MODEL):
    show = results.copy()
    for c in ["Test accuracy", "CV accuracy", "Precision", "Recall", "F1"]:
        show[c] = (show[c] * 100).map("{:.1f}%".format)
    show["CV std"] = (show["CV std"] * 100).map("±{:.1f}".format)
    show["Train time (s)"] = show["Train time (s)"].map("{:.2f}".format)
    show["Model"] = show["Model"].map(lambda m: f"{m} *" if m == app_model else m)
    print(show.to_string(index=False))
    print(f"\n* = the model used in the app. CV std is in percentage points.")


def main():
    if not DATA.exists():
        raise SystemExit(f"{DATA} not found. Put the Kaggle CSV there first.")
    df = pd.read_csv(DATA)
    print(f"Comparing models on {len(df):,} rows, {df['label'].nunique()} crops\n")
    results = compare(df, verbose=True)

    print("\n=== Model comparison ===\n")
    print_table(results)

    OUT_DIR.mkdir(exist_ok=True)
    results.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    plot(results, OUT_DIR / "model_comparison.png")
    print(f"\nSaved: {OUT_DIR / 'model_comparison.csv'}")
    print(f"Saved: {OUT_DIR / 'model_comparison.png'}  (open it in VS Code to see the chart)")


if __name__ == "__main__":
    main()
