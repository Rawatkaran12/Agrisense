"""Extra Random Forest accuracy checks for Agrisense (not used by the app).

Run from the project folder:   python src/extra_accuracy.py

Reads data/crop_data.csv and prints:
  1. OOB (out-of-bag) score
  2. Top-1 / Top-3 accuracy
  3. Cohen's kappa and Matthews correlation coefficient (MCC)
  4. Hyperparameter tuning with GridSearchCV
  5. Permutation importance
Same split as train.py (80/20, stratified, seed 42), so numbers are comparable.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, cohen_kappa_score, matthews_corrcoef, top_k_accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "crop_data.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def main():
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 1. OOB score: each tree is tested on the rows it did not see in training.
    model = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print(f"1. OOB score (no separate test set needed): {model.oob_score_:.4f}")

    # 2. Top-1 and Top-3 accuracy (the app shows the 3 best crops).
    proba = model.predict_proba(X_test)
    pred = model.classes_[np.argmax(proba, axis=1)]
    print(f"2. Top-1 accuracy: {accuracy_score(y_test, pred):.4f}")
    print(f"   Top-3 accuracy: {top_k_accuracy_score(y_test, proba, k=3, labels=model.classes_):.4f}")

    # 3. Chance-corrected agreement.
    print(f"3. Cohen's kappa: {cohen_kappa_score(y_test, pred):.4f}")
    print(f"   MCC:           {matthews_corrcoef(y_test, pred):.4f}")

    # 4. Hyperparameter tuning (small grid so it runs in about a minute).
    grid = {
        "n_estimators": [100, 300],
        "max_depth": [None, 10, 20],
        "max_features": ["sqrt", "log2"],
        "min_samples_leaf": [1, 2],
    }
    search = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1), grid, cv=5, scoring="accuracy"
    )
    search.fit(X_train, y_train)
    best_test = accuracy_score(y_test, search.best_estimator_.predict(X_test))
    print("4. GridSearchCV")
    print(f"   Best settings:   {search.best_params_}")
    print(f"   Best CV accuracy: {search.best_score_:.4f}")
    print(f"   Test accuracy with best settings: {best_test:.4f}")

    # 5. Permutation importance: accuracy drop when one feature is shuffled.
    result = permutation_importance(
        model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
    )
    print("5. Permutation importance (drop in accuracy when the feature is shuffled)")
    for i in np.argsort(result.importances_mean)[::-1]:
        print(f"   {FEATURES[i]:<12} {result.importances_mean[i]:.4f} +/- {result.importances_std[i]:.4f}")


if __name__ == "__main__":
    main()
