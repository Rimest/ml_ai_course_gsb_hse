"""Обучение и проверка uplift-моделей на одном разбиении по клиентам."""
from copy import copy
from importlib import import_module
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from x5_utils import uplift_score

uf = import_module("09_uplift_features")

UPLIFT = "Uplift@30%, п.п."


def lightgbm(depth=2, trees=50, seed=42):
    return lgb.LGBMClassifier(n_estimators=trees, max_depth=depth, num_leaves=2**depth,
                              min_child_samples=100, learning_rate=0.05,
                              random_state=seed, n_jobs=4, verbosity=-1)


class UpliftModel:
    """На входе одна строка на клиента. При прогнозе нужны только признаки."""

    def __init__(self, estimator, columns, method="T", regressor=None):
        self.estimator = estimator
        self.columns = columns
        self.method = method
        self.regressor = regressor

    def fit(self, data):
        x = data[self.columns]
        t, y = data.treatment_flg, data.target
        if self.method in ("T", "X"):
            x1, x0 = x[t == 1], x[t == 0]
            self.sms = clone(self.estimator).fit(x1, y[t == 1])
            self.control = clone(self.estimator).fit(x0, y[t == 0])
            if self.method == "X":
                d1 = y[t == 1] - self.control.predict_proba(x1)[:, 1]
                d0 = self.sms.predict_proba(x0)[:, 1] - y[t == 0]
                self.effect_sms = clone(self.regressor).fit(x1, d1)
                self.effect_control = clone(self.regressor).fit(x0, d0)
        elif self.method == "CT":
            # В эксперименте вероятность назначения SMS равна 1/2.
            z = (t == y).astype(int)
            self.classifier = clone(self.estimator).fit(x, z)
        elif self.method == "R":
            inner = StratifiedKFold(5, shuffle=True, random_state=self.estimator.random_state)
            purchase_oof = cross_val_predict(self.estimator, x, y, cv=inner, method="predict_proba")[:, 1]
            residuals = y - purchase_oof
            # При p = 1/2 веса (T - p)² одинаковы для всех клиентов.
            effect_target = residuals / (t - 0.5)
            self.effect = clone(self.regressor).fit(x, effect_target)
        else:
            raise ValueError(f"Неизвестный метод {self.method}")
        return self

    def predict(self, data):
        x = data[self.columns]
        if self.method == "CT":
            return 2 * self.classifier.predict_proba(x)[:, 1] - 1
        if self.method == "X":
            return (self.effect_sms.predict(x) + self.effect_control.predict(x)) / 2
        if self.method == "R":
            return self.effect.predict(x)
        return self.sms.predict_proba(x)[:, 1] - self.control.predict_proba(x)[:, 1]


def make_final_model(seed=42):
    """Выбранный R-learner для части 3. Обе стадии обучаем при вызове fit."""
    classifier = lightgbm(seed=seed)
    regressor = lgb.LGBMRegressor(**classifier.get_params())
    return UpliftModel(classifier, uf.LOYALTY + uf.PURCHASES, "R", regressor)


class ForwardCT(UpliftModel):
    """Жадный отбор по uplift@30% только на текущей обучающей части."""

    def __init__(self, estimator, candidates, seed):
        super().__init__(estimator, [], "CT")
        self.candidates = candidates
        self.seed = seed

    def _score(self, x, t, y, z, columns, splits):
        scores = []
        for seed, pairs in splits.items():
            order = np.random.default_rng(seed).permutation(columns)
            features = x[:, order]
            for train_idx, valid_idx in pairs:
                model = clone(self.estimator).set_params(random_state=seed)
                model.fit(features[train_idx], z[train_idx])
                pred = 2 * model.predict_proba(features[valid_idx])[:, 1] - 1
                scores.append(uplift_score(pred, t[valid_idx], y[valid_idx]))
        return np.mean(scores)

    def fit(self, data):
        x = data[self.candidates].to_numpy()
        t, y = data.treatment_flg.to_numpy(), data.target.to_numpy()
        z = (t == y).astype(int)
        splits = {}
        for seed in (self.seed, self.seed + 1):
            inner = StratifiedKFold(2, shuffle=True, random_state=seed)
            splits[seed] = list(inner.split(x, 2 * t + y))

        selected = []
        remaining = list(range(len(self.candidates)))
        best_score = -np.inf
        while remaining:
            scores = {}
            for feature in remaining:
                scores[feature] = self._score(x, t, y, z, selected + [feature], splits)
            # Сохраняем правило при равенстве оценок — больший номер в исходном списке.
            best_feature = max(scores, key=lambda j: (scores[j], j))
            if scores[best_feature] <= best_score:
                break
            selected.append(best_feature)
            remaining.remove(best_feature)
            best_score = scores[best_feature]
        self.columns = [self.candidates[j] for j in selected]
        return super().fit(data)


def cross_validate(model, data, folds):
    """Каждый прогноз делается на клиентах вне обучения. Время только на fit."""
    pred = np.full(len(data), np.nan)
    seconds = []
    model.fold_columns = []
    for train_idx, valid_idx in folds:
        train, valid = data.iloc[train_idx], data.iloc[valid_idx]
        start = perf_counter()
        fitted = copy(model).fit(train)
        seconds.append(perf_counter() - start)
        model.fold_columns.append(fitted.columns.copy())
        pred[valid_idx] = fitted.predict(valid)
    assert np.isfinite(pred).all()
    return pred, np.mean(seconds)


def gain_curve(pred, t, y):
    """Накопленный эффект в покупателях по общему рейтингу (лекция 14, слайд 23)."""
    pred, t, y = np.asarray(pred), np.asarray(t), np.asarray(y)
    if pred.ndim != 1 or pred.shape != t.shape or pred.shape != y.shape:
        raise ValueError("Для каждого клиента нужны прогноз, группа и результат покупки.")
    if not np.isfinite(pred).all() or not np.isin(y, [0, 1]).all() or set(np.unique(t)) != {0, 1}:
        raise ValueError("Проверьте прогнозы, наличие обеих групп и бинарные метки покупок.")

    order = np.argsort(-pred)
    # При равных прогнозах берём весь блок. До появления обеих групп эффект неизвестен.
    end = np.r_[np.diff(pred[order]) != 0, True]
    sms = t[order]
    n1, n0 = sms.cumsum()[end], (1 - sms).cumsum()[end]
    y1 = (sms * y[order]).cumsum()[end]
    y0 = ((1 - sms) * y[order]).cumsum()[end]
    ok = (n1 > 0) & (n0 > 0)
    delta = y1[ok] / n1[ok] - y0[ok] / n0[ok]
    size = n1[ok] + n0[ok]
    share = size / len(y)
    qini = delta * n1[ok] / len(y)
    return pd.DataFrame({"share": np.r_[0, share], "gain": np.r_[0, delta * size],
                         "qini": np.r_[0, qini - share * qini[-1]]})


def gain_metrics(curve, rates=(0.10, 0.20, 0.30, 0.50)):
    """Охват задаём долей от 0 до 1. При одинаковых максимумах берём меньший охват."""
    if not all(0 <= k <= 1 for k in rates):
        raise ValueError("Укажите охват в долях от 0 до 1.")
    p, gain = curve.share.to_numpy(), curve.gain.to_numpy()
    peak = gain.argmax()
    return {
        "AUUC": np.trapezoid(gain, p),
        **{f"Uplift@{100*k:g}%": np.interp(k, p, gain) for k in rates},
        "Uplift_max": gain[peak],
        "Охват в максимуме, %": 100 * p[peak],
    }


def metrics(pred, t, y):
    """Метрика X5 по двум группам и метрики по общему списку клиентов."""
    curve = gain_curve(pred, t, y)
    gains = gain_metrics(curve)
    return {
        UPLIFT: 100 * uplift_score(np.asarray(pred), np.asarray(t), np.asarray(y)),
        "AUUC × 100": 100 * gains["AUUC"] / len(y),
        "Qini × 100": 100 * np.trapezoid(curve.qini, curve.share),
        **gains,
    }


def evaluate_model(model, data, folds):
    """Считаем метрики один раз, когда получены все прогнозы модели."""
    pred, seconds = cross_validate(model, data, folds)
    row = metrics(pred, data.treatment_flg.to_numpy(), data.target.to_numpy())
    row["Время, с/фолд"] = seconds
    return pred, row


def paired_intervals(names, cv_results, boot):
    """Из результата первой модели вычитаем остальные на одних и тех же клиентах."""
    reference = names[0]
    rows = {}
    for name in names:
        score = cv_results[name][UPLIFT]
        gap = cv_results[reference][UPLIFT] - score
        low, high = np.percentile(100 * (boot[reference] - boot[name]), [2.5, 97.5])
        rows[name] = [score, gap, low, high]
    columns = ["OOF, п.п.", "Разница, п.п.", "Нижняя граница", "Верхняя граница"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns)


def conversion_table(pred, t, y, rate=0.30, label=""):
    """Конверсия в среднем и при заданном охвате внутри каждой группы."""
    pred, t, y = np.asarray(pred), np.asarray(t), np.asarray(y)
    order = np.argsort(-pred)
    rates = {}
    for flag, name in [(1, "С SMS, %"), (0, "Без SMS, %")]:
        group = y[order][t[order] == flag]
        top = group[:int(rate * len(group))]
        rates[name] = [100 * group.mean(), 100 * top.mean()]
    table = pd.DataFrame(rates, index=["Вся выборка", f"Топ-{rate:.0%} {label}".strip()])
    table["Uplift, п.п."] = table["С SMS, %"] - table["Без SMS, %"]
    return table


def evaluate_policy(data, rate, start=0):
    """Адресаты между двумя долями общего списка и конверсия в каждой группе."""
    if not 0 <= start < rate <= 1:
        raise ValueError("Границы охвата должны удовлетворять 0 ≤ start < rate ≤ 1.")
    ranked = data.sort_values(["uplift", "client_id"], ascending=[False, True])
    selected = ranked.iloc[int(start * len(data)):int(rate * len(data))]
    table = selected.groupby("treatment_flg").target.agg(["size", "sum", "mean"])
    table.columns = ["Клиентов", "Купили", "Конверсия, %"]
    table["Конверсия, %"] *= 100
    return selected, table.rename(index={0: "Контроль", 1: "С SMS"}).rename_axis(None)


def evaluate_split(models, train, holdout):
    """Переобучаем копии моделей и возвращаем прогнозы с ключом client_id."""
    assert train.client_id.is_unique and holdout.client_id.is_unique
    assert not holdout.client_id.isin(train.client_id).any()
    fitted = {name: copy(model).fit(train) for name, model in models.items()}
    predictions = {"Мало чеков": -holdout.n_trn.to_numpy(dtype=float)}
    for name, model in fitted.items():
        predictions[name] = model.predict(holdout)
    t, y = holdout.treatment_flg.to_numpy(), holdout.target.to_numpy()
    scores = {name: 100 * uplift_score(pred, t, y) for name, pred in predictions.items()}
    return fitted, pd.DataFrame(predictions, index=holdout.client_id), pd.Series(scores)


def summary_table(models, scores, valid_uplift, feature_names=None):
    """Показываем алгоритм, способ оценки эффекта и набор признаков раздельно."""
    algorithms = {"Pipeline": "Логистическая регрессия", "RandomForestClassifier": "Случайный лес",
                  "LGBMClassifier": "LightGBM", "XGBClassifier": "XGBoost", "CatBoostClassifier": "CatBoost"}
    feature_names = feature_names or {}
    labels = {"Мало чеков": ("Мало чеков", "Правило", "Число чеков")}
    for name, model in models.items():
        estimator = model.estimator
        algorithm = algorithms[type(estimator).__name__]
        if algorithm == "XGBoost":
            algorithm += f" (шаг {estimator.learning_rate})".replace(".", ",")
        if model.method == "R":
            algorithm += f" ({model.regressor.n_estimators} деревьев)"
        features = feature_names.get(tuple(model.columns), f"Признаков: {len(model.columns)}")
        if isinstance(model, ForwardCT):
            features = f"Отбор из {len(model.candidates)}"
        method = "CT" if model.method == "CT" else model.method + "-learner"
        labels[name] = algorithm, method, features

    table = pd.DataFrame.from_dict(labels, orient="index", columns=["Модель", "Метод", "Признаки"])
    table["OOF, п.п."] = scores[UPLIFT]
    table["Valid, п.п."] = valid_uplift
    table["Test, п.п."] = "отложен"
    return table.join(scores.drop(columns=UPLIFT)).sort_values("OOF, п.п.", ascending=False)


def compare_keys(before, after, t, y, seed, repeats=2000):
    """Сколько новых клиентов вошло в топ X5 и как изменился uplift в п.п."""
    def selected(scores, flag):
        order = np.argsort(-scores)
        group = order[t[order] == flag]
        return set(group[:int(0.30 * len(group))])

    rng = np.random.default_rng(seed)
    delta = []
    for _ in range(repeats):
        i = rng.integers(len(y), size=len(y))
        delta.append(100 * (uplift_score(after[i], t[i], y[i]) - uplift_score(before[i], t[i], y[i])))
    low, high = np.percentile(delta, [2.5, 97.5])
    return {"Новые с SMS": len(selected(after, 1) - selected(before, 1)),
            "Новые в контроле": len(selected(after, 0) - selected(before, 0)),
            "Нижняя граница": low, "Верхняя граница": high}


def order_sensitivity(pred, t, y, repeats=20):
    """Переставляем строки вместе с группами и покупками. Модель не переобучаем."""
    scores = []
    for seed in range(repeats):
        i = np.random.default_rng(seed).permutation(len(y))
        scores.append(100 * uplift_score(pred[i], t[i], y[i]))
    return {"На исходных данных, п.п.": 100 * uplift_score(pred, t, y),
            "Минимум, п.п.": min(scores), "Максимум, п.п.": max(scores)}


def repeated_scores(models, data, seeds):
    """Меняем только внешнее разбиение. На каждом считаем X5 по всем OOF-прогнозам."""
    t, y = data.treatment_flg.to_numpy(), data.target.to_numpy()
    scores = {}
    for seed in seeds:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        folds = list(cv.split(data, 2 * t + y))
        scores[seed] = {}
        for label, model in models.items():
            pred, _ = cross_validate(model, data, folds)
            scores[seed][label] = 100 * uplift_score(pred, t, y)
    return pd.DataFrame.from_dict(scores, orient="index").rename_axis("Seed")
