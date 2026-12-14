"""Step 4: write the files the Streamlit app reads.

data/predictions_touring.csv   live touring visits with both probabilities (venue/promoter view)
data/local_artists.csv         local acts ranked by recent Michigan activity (radio view)
data/prediction_log.csv        every prediction ever made, with the run date, for monitoring
data/monitoring.csv            predictions whose 12-month window has now closed, scored against what happened
data/alerts.csv                problems found by the production checks (thresholds in config.py), shown in the app
"""
import os
import json
import datetime
import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
from step3_train import load_registry, latest_promoted


def score_live(visits):
    live = visits[(visits["split"] == "live") & (visits["is_local"] == 0)].copy()
    for c in config.CATEGORICAL:
        live[c] = live[c].astype(str)
    for target in config.TARGETS:
        path = os.path.join(config.MODEL_DIR, f"{target}.joblib")
        if not os.path.exists(path) or len(live) == 0:
            continue
        model = joblib.load(path)
        # use the features the production model was trained with (it may be an older model
        # if the latest retrain was not promoted)
        info = latest_promoted(target)
        feats = info["features"] if info else config.NUMERIC + config.CATEGORICAL
        live["prob_" + target] = model.predict_proba(live[feats])[:, 1].round(3)
    keep = ["artist_key", "artist_name", "visit_num", "start", "end", "cities", "venues", "main_region",
            "prior_mi_visits", "regions_played_before"] + [c for c in live.columns if c.startswith("prob_")]
    return live[keep]


def local_summary(shows, visits):
    local_keys = set(visits.loc[visits["is_local"] == 1, "artist_key"])
    reasons = {}
    for _, r in visits[visits["is_local"] == 1].iterrows():
        reasons[r["artist_key"]] = r["local_reason"]
    today = config.TODAY
    one_year_ago = today - datetime.timedelta(days=365)
    two_years_ago = today - datetime.timedelta(days=730)

    stats = {}
    for _, sh in shows.iterrows():
        key = sh["artist_key"]
        if key not in local_keys:
            continue
        d = datetime.date.fromisoformat(str(sh["date"]))
        if key not in stats:
            stats[key] = {"artist_key": key, "artist_name": sh["artist_name"], "total_mi_shows": 0,
                          "shows_last_12mo": 0, "shows_prev_12mo": 0, "regions_last_12mo": set(),
                          "last_show": None, "last_city": "", "last_venue": ""}
        s = stats[key]
        s["total_mi_shows"] += 1
        if d > one_year_ago:
            s["shows_last_12mo"] += 1
            s["regions_last_12mo"].add(sh["region"])
        elif d > two_years_ago:
            s["shows_prev_12mo"] += 1
        if s["last_show"] is None or d > s["last_show"]:
            s["last_show"] = d
            s["last_city"] = sh["city"]
            s["last_venue"] = sh["venue_name"]

    rows = []
    for key, s in stats.items():
        rows.append({
            "artist_key": key,
            "artist_name": s["artist_name"],
            "why_local": reasons.get(key, ""),
            "total_mi_shows": s["total_mi_shows"],
            "shows_last_12mo": s["shows_last_12mo"],
            "shows_prev_12mo": s["shows_prev_12mo"],
            "change_vs_prev_year": s["shows_last_12mo"] - s["shows_prev_12mo"],
            "regions_last_12mo": ", ".join(sorted(s["regions_last_12mo"])),
            "n_regions_last_12mo": len(s["regions_last_12mo"]),
            "last_show": s["last_show"].isoformat(),
            "last_city": s["last_city"],
            "last_venue": s["last_venue"],
        })
    out = pd.DataFrame(rows)
    if len(out) > 0:
        out = out.sort_values(["shows_last_12mo", "change_vs_prev_year"], ascending=False)
    return out


def update_monitoring(predictions, visits):
    """Log today's predictions, then score any old predictions whose answer is now known."""
    log_path = os.path.join(config.DATA_DIR, "prediction_log.csv")
    today_log = predictions.copy()
    today_log["predicted_on"] = config.TODAY.isoformat()
    if os.path.exists(log_path):
        old = pd.read_csv(log_path)
        old = old[old["predicted_on"] != config.TODAY.isoformat()]   # rerun on the same day replaces
        log = pd.concat([old, today_log], ignore_index=True)
    else:
        log = today_log
    log.to_csv(log_path, index=False)

    # join old predictions to current labels (a visit is identified by artist + start date)
    labels = visits[["artist_key", "start", "end", "returned_12mo", "new_region"]].rename(columns={"end": "end_now"})
    joined = log.drop(columns=["end"], errors="ignore").merge(labels, on=["artist_key", "start"], how="left")
    # Only score a day's predictions once a full year has passed since that day, so every visit
    # in the batch has its answer. Scoring a batch early is biased either way: a YES can be known
    # early (the artist came back after 3 months) but a NO only when the year is up, and the
    # visits whose year ends first are the ones that had already gone months without a return.
    batch_complete = pd.to_datetime(joined["predicted_on"]) + pd.Timedelta(days=config.RETURN_WINDOW_DAYS) \
        <= pd.Timestamp(config.TODAY)
    joined = joined[batch_complete]
    rows = []
    for run_date in sorted(joined["predicted_on"].unique()):
        batch = joined[joined["predicted_on"] == run_date]
        for target in config.TARGETS:
            col = "prob_" + target
            if col not in batch:
                continue
            known = batch[batch[target].notna() & batch[col].notna()]
            if len(known) == 0:
                continue
            hits = 0
            for _, r in known.iterrows():
                if (r[col] >= 0.5) == (r[target] == 1):
                    hits += 1
            auc = None
            if known[target].nunique() == 2:   # ROC-AUC needs both YES and NO answers
                auc = round(float(roc_auc_score(known[target], known[col])), 3)
            rows.append({"predicted_on": run_date, "target": target, "n_resolved": len(known),
                         "roc_auc": auc,
                         "accuracy": round(hits / len(known), 3),
                         "avg_predicted": round(float(known[col].mean()), 3),
                         "actual_yes_rate": round(float(known[target].mean()), 3)})
    pd.DataFrame(rows, columns=["predicted_on", "target", "n_resolved", "roc_auc", "accuracy",
                                "avg_predicted", "actual_yes_rate"]).to_csv(
        os.path.join(config.DATA_DIR, "monitoring.csv"), index=False)
    print(f"  prediction log: {len(log)} rows; {len(rows)} resolved batches scored")
    return rows


def build_alerts(monitor_rows):
    """Check the production models against the thresholds in config.py and write data/alerts.csv.
    Levels: error = the model is performing badly, warning = something needs a look."""
    registry = load_registry()
    alerts = []
    for target in config.TARGETS:
        current = latest_promoted(target, registry)
        entries = [e for e in registry if e["target"] == target]
        if entries and entries[-1].get("promoted") is False:
            alerts.append(("warning", target, f"Latest retrain ({entries[-1]['version']}) was not deployed: "
                           f"{entries[-1].get('promotion_reason', '')}. The app still uses the previous model."))
        if current:
            auc = current["test_metrics"].get("roc_auc")
            if auc is not None and auc < config.MIN_ROC_AUC:
                alerts.append(("error", target, f"The production model's test ROC-AUC is {auc}, "
                               f"below the minimum {config.MIN_ROC_AUC}."))

        # most recent prediction date with enough known answers to judge
        resolved = [r for r in monitor_rows if r["target"] == target
                    and r["n_resolved"] >= config.MIN_RESOLVED_FOR_ALERT]
        if not resolved:
            continue
        r = resolved[-1]
        if r["roc_auc"] is not None and r["roc_auc"] < config.MIN_ROC_AUC:
            alerts.append(("error", target, f"Predictions made on {r['predicted_on']} scored ROC-AUC {r['roc_auc']} "
                           f"on {r['n_resolved']} visits whose answer is now known (minimum {config.MIN_ROC_AUC}). "
                           "Retrain and check the data."))
        if current:
            expected = current["test_metrics"].get("yes_rate")
            if expected is not None and abs(r["actual_yes_rate"] - expected) > config.MAX_YES_RATE_SHIFT:
                alerts.append(("warning", target, f"The real YES rate for predictions made on {r['predicted_on']} "
                               f"was {r['actual_yes_rate']}, but the model was tested on a YES rate of {expected}. "
                               "Touring patterns may have changed; consider retraining."))
    out = pd.DataFrame([{"checked_on": config.TODAY.isoformat(), "level": lvl, "target": t, "message": m}
                        for lvl, t, m in alerts], columns=["checked_on", "level", "target", "message"])
    out.to_csv(os.path.join(config.DATA_DIR, "alerts.csv"), index=False)
    print(f"  alerts: {len(out)}" + "".join(f"\n    [{lvl}] {t}: {m}" for lvl, t, m in alerts))


def run():
    print("Step 4: predictions and app files")
    visits = pd.read_csv(os.path.join(config.DATA_DIR, "visits.csv"))
    shows = pd.read_csv(os.path.join(config.DATA_DIR, "shows.csv"))
    predictions = score_live(visits)
    predictions.to_csv(os.path.join(config.DATA_DIR, "predictions_touring.csv"), index=False)
    local = local_summary(shows, visits)
    local.to_csv(os.path.join(config.DATA_DIR, "local_artists.csv"), index=False)
    print(f"  {len(predictions)} live touring predictions, {len(local)} local artists")
    monitor_rows = update_monitoring(predictions, visits)
    build_alerts(monitor_rows)


if __name__ == "__main__":
    run()
