"""Обучение трёх семейств и оценка на временны́х выборках."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .features import CreditFeatures


SEED = 42
THREADS = 4
FAMILY_NAMES = {
    "logistic": "Логистическая регрессия",
    "random_forest": "Случайный лес",
    "catboost": "CatBoost",
}
GRIDS = {
    "logistic": {"C": [0.01, 0.1, 1.0, 10.0]},
    "random_forest": {"max_depth": [8, 14], "min_samples_leaf": [20, 80]},
    "catboost": {"depth": [4, 6], "learning_rate": [0.03, 0.08]},
}
CATBOOST_PARAMS = {
    "iterations": 1000,
    "early_stopping_rounds": 80,
    "eval_metric": "AUC",
    "loss_function": "Logloss",
    "allow_writing_files": False,
    "verbose": False,
}


@dataclass
class FittedModel:
    feature_builder: CreditFeatures
    estimator: object

    def predict_proba(self, X):
        """Вероятности классов 0/1 в порядке строк X."""
        return self.estimator.predict_proba(self.feature_builder.transform(X))


def fit_model(family, params, variant, train, validation, features, categorical):
    """Fit на train, validation передаётся CatBoost для выбора числа итераций."""
    feature_builder = CreditFeatures(tuple(features), tuple(categorical), variant)
    with threadpool_limits(limits=THREADS if family == "catboost" else 1):
        start = perf_counter()
        X = feature_builder.fit_transform(train)
        cats = feature_builder.categorical_columns(X)
        if family == "catboost":
            estimator = CatBoostClassifier(
                **CATBOOST_PARAMS, **params, cat_features=cats, random_seed=SEED,
                thread_count=THREADS,
            )
            estimator.fit(
                X, train["y"], eval_set=(feature_builder.transform(validation), validation["y"]),
                use_best_model=True,
            )
            iterations = estimator.tree_count_
        else:
            nums = [c for c in X.columns if c not in cats]
            imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
            logistic = family == "logistic"
            numeric = make_pipeline(imputer, StandardScaler()) if logistic else imputer
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=logistic)
            preprocess = ColumnTransformer(
                [("numeric", numeric, nums), ("categorical", encoder, cats)],
                sparse_threshold=1.0 if logistic else 0.0,
            )
            base = (
                LogisticRegression(max_iter=1000, random_state=SEED, **params)
                if logistic
                else RandomForestClassifier(
                    n_estimators=160, max_features="sqrt", random_state=SEED,
                    n_jobs=THREADS, **params,
                )
            )
            estimator = make_pipeline(preprocess, base)
            estimator.fit(X, train["y"])
            iterations = None
        elapsed = perf_counter() - start
    return FittedModel(feature_builder, estimator), elapsed, iterations


def probability_metrics(y, probability):
    auc = roc_auc_score(y, probability)
    return {
        "roc_auc": auc,
        "gini": 2 * auc - 1,
        "average_precision": average_precision_score(y, probability),
        "brier": brier_score_loss(y, probability),
        "log_loss": log_loss(y, probability, labels=[0, 1]),
    }


def assess_candidate(family, params, variant, train, validation, features, categorical):
    model, elapsed, iterations = fit_model(
        family, params, variant, train, validation, features, categorical
    )
    probability = model.predict_proba(validation)[:, 1]
    metrics = probability_metrics(validation["y"], probability)
    row = {
        "model": family, "features": variant, "params": params, "fit_seconds": elapsed,
        "trees_boosting": iterations, **metrics,
    }
    return model, row


def run_experiments(train, validation, features, categorical):
    """Подбор на engineered, парная проверка raw и одно исключение условий кредита."""
    tuning, ablations, selected_rows, fitted = [], [], [], {}
    for family, grid in GRIDS.items():
        best_model, best_row = None, None
        for params in ParameterGrid(grid):
            model, row = assess_candidate(
                family, params, "engineered", train, validation, features, categorical
            )
            tuning.append(row)
            if best_row is None or row["roc_auc"] > best_row["roc_auc"]:
                best_model, best_row = model, row
            print(f"{FAMILY_NAMES[family]} {params}: AUC={row['roc_auc']:.6f}, "
                  f"fit={row['fit_seconds']:.2f} с", flush=True)

        raw_model, raw_row = assess_candidate(
            family, best_row["params"], "raw", train, validation, features, categorical
        )
        ablations.extend((raw_row, best_row))
        if raw_row["roc_auc"] >= best_row["roc_auc"]:
            best_model, best_row = raw_model, raw_row
        selected_rows.append(best_row.copy())
        fitted[family] = best_model

    champion = max(selected_rows, key=lambda row: row["roc_auc"])
    # Сравнение без int_rate/installment и payment_to_income для engineered-версии.
    engineered = max(
        (row for row in tuning if row["model"] == champion["model"]),
        key=lambda row: row["roc_auc"],
    )
    _, no_price_row = assess_candidate(
        champion["model"], engineered["params"], "no_pricing",
        train, validation, features, categorical,
    )
    ablations.append(no_price_row)

    for row in selected_rows:
        p = fitted[row["model"]].predict_proba(train)[:, 1]
        row["train_roc_auc"] = roc_auc_score(train["y"], p)
    return fitted, pd.DataFrame(tuning), pd.DataFrame(ablations), pd.DataFrame(selected_rows), champion["model"]


def build_comparison(selected, train, validation):
    p0 = train["y"].mean()
    baseline = probability_metrics(validation["y"], np.full(len(validation), p0))
    data = pd.concat(
        [pd.DataFrame([{
            "model": "constant", "features": "none", "fit_seconds": 0.0,
            "train_roc_auc": 0.5, **baseline,
        }]), selected],
        ignore_index=True,
    ).rename(columns={"roc_auc": "val_roc_auc"})
    data["test_roc_auc"] = np.nan
    return data[[
        "model", "features", "val_roc_auc", "test_roc_auc", "fit_seconds", "train_roc_auc",
        "gini", "average_precision", "brier", "log_loss",
    ]]


def predict_cohort(models, frame):
    """Один прогноз на пару модель и loan_id, с исходными вероятностями."""
    return pd.concat(
        [frame[["loan_id"]].assign(model=name, p_default=model.predict_proba(frame)[:, 1])
         for name, model in models.items()],
        ignore_index=True,
    )
