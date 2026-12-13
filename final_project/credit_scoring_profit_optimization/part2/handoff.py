"""Артефакты для части 3 и оценка из уже открытой финальной когорты."""

import json
import platform
from importlib.metadata import version

import pandas as pd
from joblib import dump

from notebooks.part1_contract import exact_join

from .models import CATBOOST_PARAMS, SEED, THREADS, predict_cohort, probability_metrics


def export_handoff(output, models, tables, cohorts, champion, manifest):
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    for name, model in models.items():
        dump(model, output / f"{name}.joblib", compress=3)
    for split in ("val_cal", "val_rule"):
        predict_cohort(models, cohorts[split]).to_csv(
            output / f"predictions_{split}.csv.gz", index=False, compression="gzip"
        )
    chosen = tables["selected"][["model", "features", "params", "trees_boosting"]]
    metadata = {
        "champion": champion,
        "selection_metric": "ROC-AUC on val_model",
        "test_evaluated": False,
        "train_default_rate": float(cohorts["train"]["y"].mean()),
        "training_seed": SEED,
        "tree_threads": THREADS,
        "catboost_fixed_parameters": CATBOOST_PARAMS,
        "models": json.loads(chosen.to_json(orient="records")),
        "accepted_sha256": manifest["accepted_sha256"],
        "split_counts": manifest["split_counts"],
        "selected_features": manifest["selected_features"],
        "categorical_features": manifest["categorical_features"],
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "catboost", "joblib", "kagglehub",
            )},
        },
    }
    (output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    return metadata


def score_frozen_test(models, test_features, final_test, train_default_rate):
    """Вызывать при общем финальном прогоне с результатом load_final_test."""
    if not (test_features["split"].eq("test").all() and final_test["split"].eq("test").all()):
        raise ValueError("Нужны признаки и исходы только финальной когорты")
    frame = exact_join(test_features, final_test[["loan_id", "y"]], "test + frozen outcomes")
    predictions = predict_cohort(models, frame)
    predictions = pd.concat(
        [predictions, frame[["loan_id"]].assign(model="constant", p_default=train_default_rate)],
        ignore_index=True,
    )
    rows = []
    for name, scores in predictions.groupby("model", sort=False):
        joined = exact_join(frame[["loan_id", "y"]], scores, "test + predictions")
        rows.append({"model": name, **probability_metrics(joined["y"], joined["p_default"])})
    return predictions, pd.DataFrame(rows).add_prefix("test_").rename(columns={"test_model": "model"})
