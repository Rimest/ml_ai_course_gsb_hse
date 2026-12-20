"""Важность фиксированного набора признаков R-learner на обучающих фолдах."""
from copy import copy
from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import x5_utils as U

um = import_module("10_uplift_models")
plots = import_module("11_uplift_plots")
BLUE, GRAY, ORANGE = plots.BLUE, plots.GRAY, plots.ORANGE


def tree_importance(model, data, folds):
    """Gain модели эффекта и снижение Gini в двух лесах, предсказывающих покупку."""
    forest = RandomForestClassifier(n_estimators=50, max_depth=6, min_samples_leaf=100,
                                    criterion="gini", random_state=model.estimator.random_state, n_jobs=4)
    r = copy(model)
    t = um.UpliftModel(forest, model.columns)
    gains, gini, mdi = [], [], []
    for train_idx, _ in folds:
        train = data.iloc[train_idx]
        r.fit(train)
        gain = r.effect.booster_.feature_importance(importance_type="gain")
        gains.append(100 * gain / gain.sum() if gain.sum() else gain)

        t.fit(train)
        for arm in (t.sms, t.control):
            mdi.append(100 * arm.feature_importances_)
            # Взвешенное снижение Gini за дерево, без нормировки суммы до единицы.
            for tree in arm.estimators_:
                gini.append(tree.tree_.compute_feature_importances(normalize=False))

    return pd.DataFrame({"Gain R, %": np.mean(gains, axis=0),
                         "Снижение Gini × 10⁴": 10_000 * np.mean(gini, axis=0),
                         "MDI леса, %": np.mean(mdi, axis=0)}, index=model.columns)


def without(model, excluded):
    columns = [c for c in model.columns if c not in excluded]
    return um.UpliftModel(model.estimator, columns, "R", model.regressor)


def importance_table(model, data, folds, scores, pred, n_boot=200, seed=42, groups=None):
    """Полная модель минус модель без признака. Интервалы по одним и тем же клиентам."""
    assert model.method == "R"
    if "part" in data:
        assert data.part.isin(["train", "valid"]).all()
    full = "Все признаки"
    results = {full: scores}
    predictions = {full: np.asarray(pred)}
    excluded = {c: [c] for c in model.columns}
    excluded.update(groups or {})
    for label, fields in excluded.items():
        reduced = without(model, fields)
        predictions[label], results[label] = um.evaluate_model(reduced, data, folds)

    boot = U.bootstrap_scores(predictions, data.treatment_flg.to_numpy(), data.target.to_numpy(),
                              n_boot, seed)
    table = um.paired_intervals(list(results), results, boot).drop(index=full, columns="OOF, п.п.")
    table = table.rename(columns={"Разница, п.п.": "Δ uplift@30%, п.п."})
    for metric in ["AUUC × 100", "Qini × 100"]:
        table[f"Δ {metric}"] = [scores[metric] - results[c][metric] for c in table.index]
    table = table.join(tree_importance(model, data, folds))
    return table.sort_values("Δ uplift@30%, п.п.", ascending=False).rename_axis("Признак")


def importance_plot(table):
    labels = {**plots.LABELS, "spent_receipt_share": "Доля чеков со списанием",
              "relative_recency": "Относительная давность покупки"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharey=True, width_ratios=[1.6, 1, 1])
    y = np.arange(len(table))
    ax = axes[0]
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    ax.hlines(y, table["Нижняя граница"], table["Верхняя граница"], color=BLUE, alpha=0.6, lw=2)
    ax.scatter(table["Δ uplift@30%, п.п."], y, color=BLUE, edgecolor="white", zorder=3)
    ax.set_yticks(y, table.rename(index=labels).index)
    ax.set_title("Uplift полной модели минус результат\nбез признака, п.п. (95% ДИ)", fontsize=10)
    ax.invert_yaxis()

    for ax, col, color in zip(axes[1:], ["Gain R, %", "MDI леса, %"], [BLUE, ORANGE]):
        bars = ax.barh(y, table[col], height=0.6, color=color)
        ax.bar_label(bars, labels=[f"{v:.1f}".replace(".", ",") for v in table[col]], padding=3, fontsize=9)
        ax.set_title(col, fontsize=11)
        ax.margins(x=0.25, y=0.02)
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelsize=9)
    fig.suptitle("Вклад признаков в прогноз эффекта SMS и вероятности покупки")
    fig.tight_layout()
    plt.show()
