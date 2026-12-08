"""Step 3: train both targets on touring acts and save the winners.

For each target:
  1. fit logistic regression (3 settings) and XGBoost (2 settings) on train
  2. pick the best of each family by validation ROC-AUC, then the better family
  3. refit the winner on train + valid, score once on test, next to a baseline rule
  4. retrain the winner without the two Last.fm features as a leakage check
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

LASTFM_FEATURES = ["log_listeners", "plays_per_listener"]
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
    return out


def baseline_prob(target, row):
    if target == "returned_12mo":
        return 1.0 if row["prior_mi_visits"] > 0 else 0.0     # "visited before"
    return 1.0 if row["regions_played_before"] >= 2 else 0.0   # "moves around the state"


def train_target(visits, target):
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
    print(f"  {target}: train={len(train)} valid={len(valid)} test={len(test)}")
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

    # 4: leakage check without Last.fm features
    numeric_no_lfm = [c for c in numeric if c not in LASTFM_FEATURES]
    feats_no_lfm = numeric_no_lfm + categorical
    no_lfm = make_pipeline(family, setting, numeric_no_lfm, categorical, train_valid[target])
    no_lfm.fit(train_valid[feats_no_lfm], train_valid[target])
    no_lfm_auc = score(list(test[target]), no_lfm.predict_proba(test[feats_no_lfm])[:, 1])["roc_auc"]

    print(f"    chosen: {family} ({setting})  test AUC {test_metrics['roc_auc']}  "
          f"baseline {base_metrics['roc_auc']}  without Last.fm {no_lfm_auc}")

    # 5: save
    version = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    joblib.dump(final, os.path.join(config.MODEL_DIR, f"{target}.joblib"))
    joblib.dump(final, os.path.join(config.MODEL_DIR, f"{target}-{version}.joblib"))   # keep history
    entry = {
        "target": target, "version": version, "trained_on": config.TODAY.isoformat(),
        "model": family, "setting": setting, "features": feats,
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "test_metrics": test_metrics, "baseline_test_metrics": base_metrics,
        "test_auc_without_lastfm": no_lfm_auc,
    }
    if HAS_MLFLOW:
        mlflow.set_experiment("michigan-comeback")
        with mlflow.start_run(run_name=f"{target}-{family}-{version}"):
            mlflow.log_params({"target": target, "model": family, "setting": setting})
            for k, v in test_metrics.items():
                if v is not None:
                    mlflow.log_metric("test_" + k, v)
            if base_metrics["roc_auc"] is not None:
                mlflow.log_metric("baseline_test_roc_auc", base_metrics["roc_auc"])
            if no_lfm_auc is not None:
                mlflow.log_metric("test_roc_auc_without_lastfm", no_lfm_auc)
            mlflow.log_artifact(os.path.join(config.MODEL_DIR, f"{target}-{version}.joblib"))
    return entry


def run():
    print("Step 3: training (touring acts only)")
    visits = pd.read_csv(os.path.join(config.DATA_DIR, "visits.csv"))
    touring = visits[visits["is_local"] == 0]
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
    run()
