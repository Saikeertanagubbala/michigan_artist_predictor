"""Step 4: write the files the Streamlit app reads.

data/predictions_touring.csv   live touring visits with both probabilities (venue/promoter view)
data/local_artists.csv         local acts ranked by recent Michigan activity (radio view)
data/prediction_log.csv        every prediction ever made, with the run date, for monitoring
data/monitoring.csv            predictions whose 12-month window has now closed, scored against what happened
"""
import os
import json
import datetime
import joblib
import pandas as pd

import config


def score_live(visits):
    live = visits[(visits["split"] == "live") & (visits["is_local"] == 0)].copy()
    for c in config.CATEGORICAL:
        live[c] = live[c].astype(str)
    for target in config.TARGETS:
        path = os.path.join(config.MODEL_DIR, f"{target}.joblib")
        if not os.path.exists(path) or len(live) == 0:
            continue
        model = joblib.load(path)
        feats = config.NUMERIC + config.CATEGORICAL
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
    labels = visits[["artist_key", "start", "returned_12mo", "new_region"]]
    joined = log.merge(labels, on=["artist_key", "start"], how="left")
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
            rows.append({"predicted_on": run_date, "target": target, "n_resolved": len(known),
                         "accuracy": round(hits / len(known), 3),
                         "avg_predicted": round(float(known[col].mean()), 3),
                         "actual_yes_rate": round(float(known[target].mean()), 3)})
    pd.DataFrame(rows, columns=["predicted_on", "target", "n_resolved", "accuracy",
                                "avg_predicted", "actual_yes_rate"]).to_csv(
        os.path.join(config.DATA_DIR, "monitoring.csv"), index=False)
    print(f"  prediction log: {len(log)} rows; {len(rows)} resolved batches scored")


def run():
    print("Step 4: predictions and app files")
    visits = pd.read_csv(os.path.join(config.DATA_DIR, "visits.csv"))
    shows = pd.read_csv(os.path.join(config.DATA_DIR, "shows.csv"))
    predictions = score_live(visits)
    predictions.to_csv(os.path.join(config.DATA_DIR, "predictions_touring.csv"), index=False)
    local = local_summary(shows, visits)
    local.to_csv(os.path.join(config.DATA_DIR, "local_artists.csv"), index=False)
    print(f"  {len(predictions)} live touring predictions, {len(local)} local artists")
    update_monitoring(predictions, visits)


if __name__ == "__main__":
    run()
