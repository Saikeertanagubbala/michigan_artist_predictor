"""Run the whole pipeline in order.

    python run_pipeline.py              pull new data, rebuild, retrain, predict
    python run_pipeline.py --no-pull    skip the API pull and rebuild from the cache
    python run_pipeline.py --no-refresh pull only missing pages; don't re-download recent years
    python run_pipeline.py --no-train   rebuild and predict with the saved models
"""
import sys

import step1_pull
import step2_build
import step3_train
import step4_predict


def main():
    args = sys.argv[1:]
    if "--no-pull" not in args:
        finished = step1_pull.run(refresh="--no-refresh" not in args)
        if not finished:
            print("Pull stopped early (rate limit). Rebuilding from what is cached so far.")
    step2_build.run()
    if "--no-train" not in args:
        step3_train.run()
    step4_predict.run()
    print("Done.")


if __name__ == "__main__":
    main()
