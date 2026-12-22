"""Преобразования полей, известных к моменту решения о выдаче."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


VARIANTS = ("raw", "engineered", "no_pricing")
PRICE_FIELDS = {"int_rate", "installment"}
MISSING_CATEGORY = "__MISSING__"


def positive_ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator.gt(0))).replace(
        [np.inf, -np.inf], np.nan
    )


class CreditFeatures(TransformerMixin, BaseEstimator):
    """Фиксированные формулы. Импутация и кодирование идут после этого шага."""

    def __init__(self, features, categorical, variant):
        self.features = features
        self.categorical = categorical
        self.variant = variant

    def fit(self, X, y=None):
        if self.variant not in VARIANTS:
            raise ValueError(f"Неизвестный набор признаков: {self.variant}")
        if not set(self.categorical) <= set(self.features):
            raise ValueError("Категории должны входить в whitelist")
        return self

    def transform(self, X):
        columns = [
            c for c in self.features
            if self.variant != "no_pricing" or c not in PRICE_FIELDS
        ]
        frame = X.loc[:, columns].copy()
        for column in columns:
            if column in self.categorical:
                frame[column] = (
                    frame[column].astype("string").fillna(MISSING_CATEGORY).astype(object)
                )
            else:
                frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        if self.variant == "raw":
            return frame

        # Общий код применим и к handoff с более узким train-whitelist.
        if {"fico_range_low", "fico_range_high"} <= set(frame):
            frame["fico_mid"] = (frame.pop("fico_range_low") + frame.pop("fico_range_high")) / 2
        if {"loan_amnt", "annual_inc"} <= set(frame):
            frame["loan_to_income"] = positive_ratio(frame["loan_amnt"], frame["annual_inc"])
        if {"installment", "annual_inc"} <= set(frame):
            frame["payment_to_income"] = positive_ratio(
                12 * frame["installment"], frame["annual_inc"]
            )
        if {"open_acc", "total_acc"} <= set(frame):
            frame["open_account_share"] = positive_ratio(frame["open_acc"], frame["total_acc"])
        for column in ("annual_inc", "revol_bal"):
            if column in frame:
                frame[f"log_{column}"] = np.log1p(frame[column].where(frame[column].ge(0)))
        return frame

    def categorical_columns(self, frame):
        return [c for c in self.categorical if c in frame]
