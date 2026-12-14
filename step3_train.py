"""Step 3: train both targets on touring acts and save the winners.

For each target:
  1. fit logistic regression (3 settings) and XGBoost (2 settings) on train
  2. pick the best of each family by validation ROC-AUC, then the better family
  3. refit the winner on train + valid, score once on test, next to a baseline rule
  4. promotion check: it replaces the production model only if it clears config.MIN_ROC_AUC,
     beats the baseline and is not worse than the current model on the same test rows
  5. save models/<target>.joblib and add an entry to models/registry.json
"""
import os
import json
import datetime
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

import config

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.tree import DecisionTreeClassifier
    HAS_XGB = False

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

REGISTRY = os.path.join(config.MODEL_DIR, "registry.json")


def make_pipeline(family, setting, numeric_cols, categorical_cols, y_train):
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), numeric_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_cols),
    ])
    if family == "logreg":
        model = LogisticRegression(C=setting, class_weight="balanced", max_iter=2000)
    elif HAS_XGB:
        pos = max(1, int(y_train.sum()))
        neg = max(1, int(len(y_train) - y_train.sum()))
        model = XGBClassifier(n_estimators=300, max_depth=setting, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, scale_pos_weight=neg / pos,
                              eval_metric="logloss", random_state=42)
    else:
        model = DecisionTreeClassifier(max_depth=setting, class_weight="balanced", random_state=42)
    return Pipeline([("prep", prep), ("model", model)])


CANDIDATES = [("logreg", 0.1), ("logreg", 1.0), ("logreg", 10.0), ("xgboost", 3), ("xgboost", 5)]


def score(y_true, prob):
    pred = [1 if p >= 0.5 else 0 for p in prob]
    out = {
        "n": int(len(y_true)),
        "yes_rate": round(float(np.mean(y_true)), 3),
        "precision_yes": round(float(precision_score(y_true, pred, zero_division=0)), 3),
        "recall_yes": round(float(recall_score(y_true, pred, zero_division=0)), 3),
        "f1_yes": round(float(f1_score(y_true, pred, zero_division=0)), 3),
        "roc_auc": None,
        "pr_auc": None,
    }
    if len(set(y_true)) == 2:
        out["roc_auc"] = round(float(roc_auc_score(y_true, prob)), 3)
        out["pr_auc"] = round(float(average_precision_score(y_true, prob)), 3)
    if len(set(prob)) > 2:   # only meaningful for real scores, not the 0/1 baseline rule
        top = np.argsort(prob)[::-1][:max(1, len(prob) // 10)]
        out["precision_top10pct"] = round(float(np.mean(np.asarray(y_true)[top])), 3)
    return out


def baseline_prob(target, row):
    if target == "returned_12mo":
        return 1.0 if row["prior_mi_visits"] > 0 else 0.0     # "visited before"
    return 1.0 if row["regions_played_before"] >= 2 else 0.0   # "moves around the state"


def print_report(model_m, base_m):
    """Test-set metrics for the model next to the baseline rule, plus what guessing would score."""
    guess = {"roc_auc": 0.5, "pr_auc": model_m["yes_rate"], "precision_top10pct": model_m["yes_rate"]}
    rows = [
        ("ROC-AUC", "roc_auc"),
        ("PR-AUC", "pr_auc"),
        ("Precision in top 10%", "precision_top10pct"),
        ("Precision (YES at 0.5)", "precision_yes"),
        ("Recall (YES at 0.5)", "recall_yes"),
        ("F1 (YES at 0.5)", "f1_yes"),
    ]
    fmt = lambda v: "   -" if v is None else f"{v:.3f}"
    print(f"    {'test metric':24} {'model':>6} {'baseline':>9} {'guessing':>9}")
    for label, key in rows:
        print(f"    {label:24} {fmt(model_m.get(key)):>6} {fmt(base_m.get(key)):>9} {fmt(guess.get(key)):>9}")
    print(f"    (YES rate in test: {model_m['yes_rate']:.3f})")


def load_registry():
    if os.path.exists(REGISTRY):
        with open(REGISTRY) as f:
            return json.load(f)
    return []


def latest_promoted(target, registry=None):
    """Registry entry of the model the app currently uses (the last one that was promoted)."""
    for entry in reversed(registry if registry is not None else load_registry()):
        if entry["target"] == target and entry.get("promoted", True):
            return entry
    return None


def current_model_auc(target, test):
    """Score the model in production on this run's test rows, so old and new models are compared
    on the same data. Returns (roc_auc or None, note)."""
    path = os.path.join(config.MODEL_DIR, f"{target}.joblib")
    info = latest_promoted(target)
    if not os.path.exists(path) or info is None:
        return None, "no current model"
    feats = info["features"]
    if any(f not in test.columns for f in feats):
        return None, "current model uses features that no longer exist"
    X = test[feats].copy()
    for c in X.columns:
        if c in config.CATEGORICAL:
            X[c] = X[c].astype(str)
    prob = joblib.load(path).predict_proba(X)[:, 1]
    return score(list(test[target]), prob)["roc_auc"], "scored on the same test rows"


def promotion_decision(new_m, base_m, current_auc, current_note):
    """Should the new model replace the one in production? Returns (yes/no, reason)."""
    new = new_m["roc_auc"]
    problems = []
    if new is None:
        problems.append("no test ROC-AUC")
    else:
        if new < config.MIN_ROC_AUC:
            problems.append(f"test ROC-AUC {new} is below the minimum {config.MIN_ROC_AUC}")
        if base_m["roc_auc"] is not None and new <= base_m["roc_auc"]:
            problems.append(f"does not beat the baseline rule ({new} vs {base_m['roc_auc']})")
        if current_auc is not None and new < current_auc - config.PROMOTE_TOLERANCE:
            problems.append(f"worse than the current model on the same test rows ({new} vs {current_auc})")
    if current_auc is None:
        # nothing usable to fall back on, so the new model goes live even if it has problems
        reason = f"promoted ({current_note})"
        return True, reason + ("; WARNING: " + "; ".join(problems) if problems else "")
    if problems:
        return False, "kept the current model: " + "; ".join(problems)
    return True, f"promoted: test ROC-AUC {new} vs current model {current_auc} and baseline {base_m['roc_auc']}"


def train_target(visits, target, save=True):
    numeric = list(config.NUMERIC)
    categorical = list(config.CATEGORICAL)
    feats = numeric + categorical

    data = visits[visits[target].notna()].copy()
    data[target] = data[target].astype(int)
    for c in categorical:
        data[c] = data[c].astype(str)
    train = data[data["split"] == "train"]
    valid = data[data["split"] == "valid"]
    test = data[data["split"] == "test"]
    print(f"\n  {target}: train={len(train)} valid={len(valid)} test={len(test)}")
    print(f"    features ({len(feats)}): {', '.join(feats)}")
    if min(len(train), len(valid), len(test)) == 0:
        print("  not enough rows in every split - skipping")
        return None

    # 1-2: choose on validation
    best = None   # (auc, family, setting)
    for family, setting in CANDIDATES:
        pipe = make_pipeline(family, setting, numeric, categorical, train[target])
        pipe.fit(train[feats], train[target])
        auc = score(list(valid[target]), pipe.predict_proba(valid[feats])[:, 1])["roc_auc"] or 0
        print(f"    valid AUC {family} {setting}: {auc}")
        if best is None or auc > best[0]:
            best = (auc, family, setting)
    _, family, setting = best

    # 3: refit on train + valid, score once on test
    train_valid = pd.concat([train, valid])
    final = make_pipeline(family, setting, numeric, categorical, train_valid[target])
    final.fit(train_valid[feats], train_valid[target])
    test_metrics = score(list(test[target]), final.predict_proba(test[feats])[:, 1])
    base_metrics = score(list(test[target]), [baseline_prob(target, r) for _, r in test.iterrows()])

    print(f"    chosen: {family} ({setting})  test AUC {test_metrics['roc_auc']}  "
          f"baseline {base_metrics['roc_auc']}")
    print_report(test_metrics, base_metrics)

    # 4: promotion check - only replace the production model if the new one is good enough
    current_auc, current_note = current_model_auc(target, test)
    promoted, reason = promotion_decision(test_metrics, base_metrics, current_auc, current_note)
    print(f"    promotion: {'YES' if promoted else 'NO'} - {reason}" + ("" if save else "  (dry run: nothing saved)"))
    if not save:
        return None

    # 5: save. The dated copy and registry entry are always kept; the production file
    # (models/<target>.joblib) is only overwritten when the model is promoted.
    version = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    joblib.dump(final, os.path.join(config.MODEL_DIR, f"{target}-{version}.joblib"))
    if promoted:
        joblib.dump(final, os.path.join(config.MODEL_DIR, f"{target}.joblib"))
    entry = {
        "target": target, "version": version, "trained_on": config.TODAY.isoformat(),
        "model": family, "setting": setting, "features": feats,
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "test_metrics": test_metrics, "baseline_test_metrics": base_metrics,
        "current_model_test_auc": current_auc,
        "promoted": promoted, "promotion_reason": reason,
    }
    if HAS_MLFLOW:
        mlflow.set_experiment("michigan-comeback")
        with mlflow.start_run(run_name=f"{target}-{family}-{version}"):
            mlflow.log_params({"target": target, "model": family, "setting": setting, "promoted": promoted})
            for k, v in test_metrics.items():
                if v is not None:
                    mlflow.log_metric("test_" + k, v)
            if base_metrics["roc_auc"] is not None:
                mlflow.log_metric("baseline_test_roc_auc", base_metrics["roc_auc"])
            mlflow.log_artifact(os.path.join(config.MODEL_DIR, f"{target}-{version}.joblib"))
    return entry


def run(save=True):
    print("Step 3: training (touring acts only)" + ("" if save else " - DRY RUN, nothing is saved"))
    visits = pd.read_csv(os.path.join(config.DATA_DIR, "visits.csv"))
    touring = visits[visits["is_local"] == 0]
    if not save:
        for target in config.TARGETS:
            train_target(touring, target, save=False)
        print("\n  Dry run finished: models/ and registry.json were not changed.")
        return
    registry = []
    if os.path.exists(REGISTRY):
        with open(REGISTRY) as f:
            registry = json.load(f)
    for target in config.TARGETS:
        entry = train_target(touring, target)
        if entry is not None:
            registry.append(entry)
    with open(REGISTRY, "w") as f:
        json.dump(registry, f, indent=2)
    print(f"  registry now has {len(registry)} entries")


if __name__ == "__main__":
    import sys
    run(save="--dry-run" not in sys.argv)
