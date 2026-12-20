"""Профили по двум прогнозам покупки и проверка на отложенных клиентах."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROFILES = ["Убеждаемые", "Лояльные", "Потерянные", "Отталкиваемые"]


def profile_scores(model, data, threshold=0.5):
    """Профиль определяют только прогнозы T-learner. Исход клиента не нужен."""
    x = data[model.columns]
    p0 = model.control.predict_proba(x)[:, 1]
    p1 = model.sms.predict_proba(x)[:, 1]
    scores = pd.DataFrame({"p0": p0, "p1": p1}, index=data.index)
    return scores.assign(profile=profile_labels(scores, threshold))


def profile_labels(scores, threshold):
    no_sms, sms = scores.p0 >= threshold, scores.p1 >= threshold
    names = np.select([~no_sms & sms, no_sms & sms, ~no_sms & ~sms], PROFILES[:3], default=PROFILES[3])
    return pd.Series(names, index=scores.index, name="profile")


def threshold_table(scores, thresholds):
    """Вероятности те же. Меняем только границы квадрантов."""
    rare = scores.profile.eq("Отталкиваемые")
    rows = {}
    for value in thresholds:
        labels = profile_labels(scores, value)
        counts = labels.value_counts().reindex(PROFILES, fill_value=0)
        same = (rare & labels.eq("Отталкиваемые")).sum()
        rows[value] = [*counts, labels.ne(scores.profile).sum(), same]
    cols = [*PROFILES, "Сменили профиль", "Остались в редкой группе"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=cols).rename_axis("Порог")


def tree_fidelity(models, x, reference):
    """Совпадение дерева и T-learner на клиентах валидации."""
    rows = {}
    for name, tree in models.items():
        pred = tree.predict(x)
        rows[name] = [100 * accuracy_score(reference, pred),
                      f1_score(reference, pred, labels=PROFILES, average="macro", zero_division=0)]
    return pd.DataFrame.from_dict(rows, orient="index", columns=["Совпадение, %", "Macro-F1"])


def leaf_table(tree, data, scores):
    """Реальный состав листьев на valid, без обучающих весов."""
    leaf = pd.Series(tree.apply(data[tree.feature_names_in_]), index=data.index, name="Лист")
    counts = pd.crosstab(leaf, scores.profile).reindex(columns=PROFILES, fill_value=0)
    rates = data.groupby([leaf, "treatment_flg"]).target.mean().unstack()
    table = pd.DataFrame({"Клиентов": counts.sum(axis=1), "Чаще всего": counts.idxmax(axis=1)})
    table = table.join(counts)
    table["Прогноз R, п.п."] = 100 * scores.uplift.groupby(leaf).mean()
    table["Разница конверсий, п.п."] = 100 * (rates[1] - rates[0])
    return table


def typical_clients(scores):
    """Ближайшая к двум медианам точка каждого непустого квадранта."""
    p = scores[["p0", "p1"]]
    center = p.groupby(scores.profile).transform("median")
    distance = (p - center).pow(2).sum(axis=1)
    return distance.groupby(scores.profile).idxmin().reindex(PROFILES).dropna()


def contributions(model, x):
    """Вклады признаков и базовый прогноз второй стадии R-learner в п.п."""
    values = model.effect.booster_.predict(x[model.columns], pred_contrib=True)
    table = pd.DataFrame(100 * values, columns=[*model.columns, "base"], index=x.index)
    np.testing.assert_allclose(table.sum(axis=1), 100 * model.predict(x), atol=1e-8)
    return table


def effect_table(data, labels, seed, n_boot=10_000, order=None):
    """Бутстрэп конверсии по группам эксперимента внутри каждого сегмента."""
    rng = np.random.default_rng(seed)
    rows = {}
    groups = data.groupby(labels, sort=False)
    names = groups.groups if order is None else order
    for name in names:
        if name not in groups.groups:
            continue
        group = groups.get_group(name)
        stats = group.groupby("treatment_flg").target.agg(["size", "mean"]).reindex([0, 1])
        n = stats["size"].fillna(0).to_numpy(dtype=int)
        rates = stats["mean"].to_numpy()
        low, high = np.nan, np.nan
        if n.min() > 0:
            samples = rng.binomial(n, rates, size=(n_boot, 2)) / n
            low, high = np.percentile(samples[:, 1] - samples[:, 0], [2.5, 97.5])
        rows[name] = [len(group), *n, *rates, rates[1] - rates[0], low, high, group.uplift.mean()]

    cols = ["Клиентов", "Контроль", "С SMS", "Без SMS, %", "С SMS, %", "Разница, п.п.",
            "Нижняя граница", "Верхняя граница", "Прогноз R, п.п."]
    result = pd.DataFrame.from_dict(rows, orient="index", columns=cols)
    result[cols[3:]] *= 100
    return result


def profile_effects(data, seed, n_boot=10_000):
    table = effect_table(data, "profile", seed, n_boot, order=PROFILES)
    effect = (data.p1 - data.p0).groupby(data.profile).mean()
    table.insert(len(table.columns) - 1, "Прогноз T, п.п.", 100 * effect)
    return table.reindex(PROFILES)


def calibration_table(data, seed, n_bins=10):
    """Децили по убыванию прогноза. При совпадениях сохраняем порядок строк."""
    ranked = data.sort_values("uplift", ascending=False, kind="stable")
    ends = np.arange(1, n_bins + 1) * len(ranked) // n_bins
    bins = np.searchsorted(ends, np.arange(len(ranked)), side="right") + 1
    return effect_table(ranked, bins, seed).rename_axis("Дециль")
