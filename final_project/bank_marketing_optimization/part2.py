"""Models for the UCI Bank Marketing project: tuning on past windows, scores, saved artifacts."""

import csv
import json
import time
import warnings
from pathlib import Path

import catboost
import joblib
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from part1 import MODEL_FIELDS

SEED = 42
NUMERIC_FIELDS = ("age", "previous")
CATEGORICAL_FIELDS = tuple(field for field in MODEL_FIELDS if field not in NUMERIC_FIELDS)
LABELS = {
    "logreg": "Логистическая регрессия",
    "forest": "Случайный лес",
    "catboost": "CatBoost",
}
MAX_FILE_BYTES = 100_000_000


def to_frame(features):
    """Turn the whitelist rows from `make_features` into a table with a fixed column order."""
    frame = pd.DataFrame(features, columns=list(MODEL_FIELDS))
    if frame.isna().any().any():
        raise ValueError("The feature table must not contain missing values")
    for field in CATEGORICAL_FIELDS:
        frame[field] = frame[field].astype(str).astype(object)
    return frame


def _preprocessor(scale_numeric):
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric, list(NUMERIC_FIELDS)),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FIELDS)),
        ]
    )


def _logreg(params):
    return Pipeline(
        [
            ("prep", _preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(C=params["C"], max_iter=2000, random_state=SEED)),
        ]
    )


def _forest(params):
    return Pipeline(
        [
            ("prep", _preprocessor(scale_numeric=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_leaf=params["min_samples_leaf"],
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=SEED,
                ),
            ),
        ]
    )


def _catboost(params):
    return CatBoostClassifier(
        iterations=300,
        depth=params["depth"],
        learning_rate=params["learning_rate"],
        cat_features=list(CATEGORICAL_FIELDS),
        random_seed=SEED,
        allow_writing_files=False,
        verbose=False,
    )


# Each grid starts from the simplest setting: on equal mean AP the first one wins.
MODELS = {
    "logreg": (_logreg, [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]),
    "forest": (_forest, [{"min_samples_leaf": n} for n in (100, 30, 10)]),
    "catboost": (
        _catboost,
        [{"depth": d, "learning_rate": lr} for d in (3, 5) for lr in (0.03, 0.1)],
    ),
}


def positive_scores(model, frame):
    """Scores of class 1, after checking that column 1 of predict_proba is class 1."""
    if list(model.classes_) != [0, 1]:
        raise ValueError(f"Unexpected class order: {list(model.classes_)}")
    # Threaded averaging over trees changes the last bits of a score from run to run.
    # One thread fixes the summation order, so equal scores stay equal and ties are
    # always broken by the same hash in `evaluate_policy`.
    final = model.steps[-1][1] if isinstance(model, Pipeline) else model
    if hasattr(final, "n_jobs"):
        final.n_jobs = 1
    return model.predict_proba(frame)[:, 1]


def tune(name, frame, y, folds):
    """Mean AP over expanding windows; every transformation is fitted inside its window."""
    factory, grid = MODELS[name]
    y = np.asarray(y)
    if len(frame) != len(y):
        raise ValueError("Features and labels must have the same length")
    entries = []
    for params in grid:
        fold_aps = []
        for fit_range, check_range in folds:
            if (
                fit_range.step != 1
                or check_range.step != 1
                or fit_range.stop > check_range.start
                or check_range.stop > len(frame)
            ):
                raise ValueError("Each window must check only rows after its training rows")
            fit = slice(fit_range.start, fit_range.stop)
            check = slice(check_range.start, check_range.stop)
            model = factory(params).fit(frame.iloc[fit], y[fit])
            scores = positive_scores(model, frame.iloc[check])
            fold_aps.append(float(average_precision_score(y[check], scores)))
        entries.append({"params": params, "fold_aps": fold_aps, "mean_ap": float(np.mean(fold_aps))})
    best = entries[0]
    for entry in entries[1:]:
        if entry["mean_ap"] > best["mean_ap"]:
            best = entry
    return entries, best["params"]


def train_all(frame, y, folds, names=None):
    """Tune every model on the past windows, then refit it on the whole train part."""
    y = np.asarray(y)
    fitted = {}
    for name in names or MODELS:
        started = time.perf_counter()
        tuning, params = tune(name, frame, y, folds)
        tuning_seconds = time.perf_counter() - started
        factory, _ = MODELS[name]
        started = time.perf_counter()
        model = factory(params).fit(frame, y)
        fit_seconds = time.perf_counter() - started
        fitted[name] = {
            "model": model,
            "params": params,
            "tuning": tuning,
            "tuning_seconds": tuning_seconds,
            "fit_seconds": fit_seconds,
        }
    return fitted


def scores_for(model, frame, ids):
    """Return `{row_id: score}` after checking length and class order."""
    scores = positive_scores(model, frame)
    return dict(zip(ids, (float(score) for score in scores), strict=True))


def expanding_windows(first_row, cuts, last_row):
    """Windows over rows `first_row..last_row`: each one is scored by a model fitted on all earlier rows.

    `cuts` are the row positions where a new window starts. With one cut there are two windows.
    Returns a list of `(fit_range, score_range)` pairs that follow each other without gaps.
    """
    edges = [first_row, *cuts, last_row]
    if any(left >= right for left, right in zip(edges, edges[1:])):
        raise ValueError("The cuts must increase and lie strictly between the first and the last row")
    return [(range(edge), range(edge, nxt)) for edge, nxt in zip(edges, edges[1:])]


def oof_scores(frame, y, ids, windows, params_by_model):
    """Out-of-fold scores: every scored row gets a score from a model that has not seen it or any later row.

    The parameters are the ones already chosen on the past windows of train; nothing is tuned here.
    Returns `{model: {row_id: score}}` for the rows covered by the windows, in row order.
    """
    y = np.asarray(y)
    if not len(frame) == len(y) == len(ids):
        raise ValueError("Features, labels and row ids must have the same length")
    scores = {name: {} for name in params_by_model}
    for fit_range, score_range in windows:
        if (
            fit_range.step != 1
            or score_range.step != 1
            or fit_range.stop > score_range.start
            or score_range.stop > len(frame)
        ):
            raise ValueError("Each window must be scored only by a model fitted on earlier rows")
        fit = slice(fit_range.start, fit_range.stop)
        score = slice(score_range.start, score_range.stop)
        for name, params in params_by_model.items():
            factory, _ = MODELS[name]
            model = factory(params).fit(frame.iloc[fit], y[fit])
            scores[name].update(scores_for(model, frame.iloc[score], ids[score]))
    return scores


def _versions():
    return {
        "scikit-learn": sklearn.__version__,
        "catboost": catboost.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def save_all(fitted, directory):
    """Save the fitted models and the tuning report; every file stays below 100 MB."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    report = {"seed": SEED, "versions": _versions(), "models": {}}
    for name, item in fitted.items():
        path = directory / f"model_{name}.joblib"
        joblib.dump(item["model"], path)
        if path.stat().st_size >= MAX_FILE_BYTES:
            raise ValueError(f"{path.name} is larger than 100 MB")
        report["models"][name] = {
            key: item[key] for key in ("params", "tuning", "tuning_seconds", "fit_seconds")
        }
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_all(directory):
    """Load what `save_all` wrote. Raises a clear error if the folder is incomplete."""
    directory = Path(directory)
    report_path = directory / "report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"{report_path} not found: run once with RETRAIN = True")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["versions"] != _versions():
        warnings.warn(
            f"Saved with {report['versions']}, running with {_versions()}. "
            "If loading fails or results differ, set RETRAIN = True.",
            stacklevel=2,
        )
    fitted = {}
    for name, saved in report["models"].items():
        path = directory / f"model_{name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run once with RETRAIN = True")
        fitted[name] = {"model": joblib.load(path), **saved}
    return fitted


def write_scores(path, ids, scores_by_model):
    """Write one table: `row_id` plus one score column per model."""
    names = list(scores_by_model)
    for scores in scores_by_model.values():
        if list(scores) != list(ids):
            raise ValueError("Scores must follow the original row order")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row_id", *names])
        for row_id in ids:
            writer.writerow([row_id, *(repr(scores_by_model[name][row_id]) for name in names)])


def read_scores(path):
    """Read a table written by `write_scores` as `{model: {row_id: score}}`."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        names = [field for field in reader.fieldnames if field != "row_id"]
        result = {name: {} for name in names}
        for row in reader:
            for name in names:
                result[name][int(row["row_id"])] = float(row[name])
    return result


def check_saved_scores(path, scores_by_model, tolerance=1e-9):
    """Compare fresh scores with a saved table. Used after loading models with RETRAIN = False."""
    saved = read_scores(path)
    if saved.keys() != scores_by_model.keys():
        raise ValueError(f"{path}: models differ from the saved ones")
    for name, scores in scores_by_model.items():
        if saved[name].keys() != scores.keys():
            raise ValueError(f"{path}: row_id set differs for {name}")
        worst = max(abs(saved[name][row_id] - score) for row_id, score in scores.items())
        if worst > tolerance:
            raise ValueError(f"{path}: scores of {name} differ from the saved ones by {worst:.3g}")
