"""Графики профилей и объяснения прогнозов на валидации."""
from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np

plots = import_module("11_uplift_plots")
PROFILES = import_module("13_uplift_profiles").PROFILES
BLUE, GRAY, ORANGE = plots.BLUE, plots.GRAY, plots.ORANGE
LABELS, number = plots.LABELS, plots.number

COLORS = dict(zip(PROFILES, ["#14816d", BLUE, "#6c7585", "#bf414e"]))


def profile_plot(scores, threshold=0.5):
    fig, ax = plt.subplots(figsize=(8, 6.7))
    ax.axhline(threshold, color=GRAY, lw=0.9)
    ax.axvline(threshold, color=GRAY, lw=0.9)
    for name, group in scores.groupby("profile"):
        ax.scatter(group.p0, group.p1, s=6, alpha=0.34, color=COLORS[name], linewidths=0)
    ax.plot([0, 1], [0, 1], color="white", lw=3)
    ax.plot([0, 1], [0, 1], ls="--", color="#263d52", lw=1.6)
    ax.text(0.06, 0.67, "Прогноз эффекта > 0", color="#263d52")
    ax.text(0.94, 0.33, "Прогноз эффекта < 0", ha="right", color="#263d52")
    corners = [(0.03, 0.96), (threshold + 0.03, 0.96), (0.03, 0.13), (threshold + 0.03, 0.13)]
    for name, (x, y) in zip(PROFILES, corners):
        n = scores.profile.eq(name).sum()
        count = f"{n:,}".replace(",", " ")
        label = f"{name}\n{count}  ({number(100 * n / len(scores))}%)"
        ax.text(x, y, label, va="top", color=COLORS[name], weight="bold", fontsize=11,
                bbox=dict(fc="white", ec="none", alpha=0.94, pad=2))
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Вероятность покупки без SMS",
           ylabel="Вероятность покупки с SMS", aspect="equal")
    ax.grid(False)
    ax.set_title("Как T-learner оценивает вероятность покупки на валидации", loc="left", pad=12)
    fig.tight_layout()
    plt.show()


def draw_tree(root, title, size):
    """Внутренний узел хранит подпись и две ветви, лист — подпись и цвет."""
    fig, ax = plt.subplots(figsize=size)
    ax.axis("off")
    ax.set_title(title, loc="left", pad=12)

    def visit(node, x, y, width):
        label, *children = node
        if len(children) == 1:
            color = children[0]
        else:
            color = "#26415a"
            for child, side, answer in zip(children, [-1, 1], ["да", "нет"]):
                pos = x + side * width
                ax.plot([x, pos], [y, y - 1], color="#afbbc6", lw=1.3, zorder=0)
                ax.text((x + pos) / 2, y - 0.5, answer, ha="center", va="center", color=GRAY,
                        fontsize=9, bbox=dict(fc="white", ec="none", pad=1))
                visit(child, pos, y - 1, width / 2)
        ax.text(x, y, label, ha="center", va="center", fontsize=10, color=color,
                bbox=dict(boxstyle="round,pad=0.55", fc="white", ec=color, lw=1.4))

    visit(root, 0, 0, 1)
    ax.margins(x=0.08, y=0.12)
    fig.tight_layout()
    plt.show()


def split_question(feature, threshold):
    """Целочисленные признаки сравниваем с целой частью порога."""
    if feature == "n_trn":
        return f"Не больше {int(threshold)} чеков?"
    if feature == "age":
        return f"Возраст до {int(threshold)} лет\nвключительно?"
    if feature == "recency_days":
        return f"Последняя покупка\n≤ {number(threshold)} дня назад?"
    if feature == "spend_per_day":
        return f"Расходы за день ≤ {number(threshold)} руб.?"
    return f"{LABELS[feature]} ≤ {number(threshold)}?"


def profile_tree(tree, leaves):
    t = tree.tree_

    def branch(i):
        if t.children_left[i] == -1:
            name = tree.classes_[t.value[i, 0].argmax()]
            n = int(leaves["Клиентов"].fillna(0).get(i, 0))
            return f"Лист {i}  ·  {n:,}\n{name}".replace(",", " "), COLORS[name]
        feature = tree.feature_names_in_[t.feature[i]]
        question = split_question(feature, t.threshold[i])
        if feature == "age":
            question += "\nПропуск " + ("влево" if t.missing_go_to_left[i] else "вправо")
        return question, branch(t.children_left[i]), branch(t.children_right[i])

    draw_tree(branch(0), "Как дерево воспроизводит профили T-learner", (14.5, 5.2))


def confusion_plot(matrix):
    share = 100 * matrix.div(matrix.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (i, j), n in np.ndenumerate(matrix.to_numpy()):
        pct = share.iloc[i, j]
        label = f"{n:,}".replace(",", " ") + f"\n{number(pct)}%"
        ax.text(j, i, label if np.isfinite(pct) else "—", ha="center", va="center",
                color="white" if pct > 65 else "black")
    ax.set_xticks(range(len(matrix)), matrix.columns)
    ax.set_yticks(range(len(matrix)), matrix.index)
    ax.set(xlabel="Прогноз дерева", ylabel="Профиль T-learner")
    ax.set_title("Совпадение профилей дерева и T-learner", loc="left", pad=12)
    ax.grid(False)
    fig.tight_layout()
    plt.show()


def effect_tree(model, examples):
    """Первое дерево регрессии эффекта со значениями его листьев."""
    booster = model.effect.booster_
    paths = booster.predict(examples[model.columns], pred_leaf=True)[:, 0]

    def branch(node):
        if "leaf_index" in node:
            ids = examples.index[paths == node["leaf_index"]]
            label = ", ".join(ids) if len(ids) else "Никто из А–Г"
            return f"{number(100 * node['leaf_value'])} п.п.\n{label}", BLUE
        feature = model.columns[node["split_feature"]]
        text = split_question(feature, node["threshold"])
        if node["missing_type"] == "NaN":
            text += "\nПропуск " + ("влево" if node["default_left"] else "вправо")
        return text, branch(node["left_child"]), branch(node["right_child"])

    root = booster.dump_model(num_iteration=1)["tree_info"][0]["tree_structure"]
    draw_tree(branch(root), f"Первое дерево из {booster.num_trees()} в модели эффекта SMS", (10.5, 4.1))


def waterfall_plot(shap_values, examples):
    """От базового прогноза к индивидуальному. Последняя строка сохраняет сумму вкладов."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.2), sharex=True)
    for ax, (key, row) in zip(axes.flat, shap_values.iterrows()):
        values = row.drop("base").sort_values(key=abs, ascending=False)
        steps = np.r_[values.iloc[:4], values.iloc[4:].sum()]
        edges = row.base + np.r_[0, steps.cumsum()]
        labels = [LABELS[c] for c in values.index[:4]] + ["Остальные признаки"]
        ax.axvline(row.base, color=GRAY, lw=1, ls="--")
        for i, step in enumerate(steps):
            color = BLUE if step > 0 else ORANGE
            ax.barh(i, step, left=edges[i], height=0.56, color=color)
            if i < len(steps) - 1:
                ax.plot([edges[i+1]] * 2, [i+0.28, i+0.72], color=GRAY, lw=0.8)
            offset = 4 if step > 0 else -4
            ax.annotate(f"{step:+.2f}".replace(".", ","), (edges[i+1], i), (offset, 0),
                        textcoords="offset points", ha="left" if step > 0 else "right", va="center",
                        fontsize=9, bbox=dict(fc="white", ec="none", pad=0.4))
        ax.set_yticks(range(len(labels)), labels, fontsize=9)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.use_sticky_edges = False
        ax.margins(x=0.22, y=0.12)
        name = examples.loc[key, "profile"]
        ax.set_title(f"{key}   {name}     {number(row.base)} → {number(edges[-1])} п.п.",
                     color=COLORS[name], fontsize=11, loc="left")
    for ax in axes.flat[len(shap_values):]:
        ax.axis("off")
    fig.suptitle("Из чего складывается прогноз R-learner для четырёх клиентов", fontsize=14)
    fig.supxlabel("Прогноз R-learner, п.п.     Пунктир отмечает базовый прогноз", fontsize=10)
    fig.tight_layout(w_pad=3, h_pad=2)
    plt.show()


def effect_plot(table):
    fig, ax = plt.subplots(figsize=(10, 4))
    y = np.arange(len(table))
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    ax.hlines(y, table["Нижняя граница"], table["Верхняя граница"], color=GRAY, lw=2)
    ax.scatter(table["Разница, п.п."], y, color="#263d52", s=55, zorder=3,
               label="Разница конверсий и 95% ДИ")
    ax.scatter(table["Прогноз T, п.п."], y - 0.17, color=ORANGE, marker="D", s=45, label="T-learner")
    ax.scatter(table["Прогноз R, п.п."], y + 0.17, color=BLUE, marker="s", s=50, label="R-learner")
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.margins(y=0.11)
    ax.set_title("Средний прогноз и разница конверсий на валидации", loc="left")
    ax.set_xlabel("Прирост конверсии, п.п.")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), frameon=False, ncol=3)
    fig.tight_layout()
    plt.show()


def threshold_plot(table):
    """Сравниваем распределение клиентов с профилями при пороге 0,50."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    y = np.arange(len(table))
    changed = table["Сменили профиль"]
    same = table["Остались в редкой группе"]
    total = table["Отталкиваемые"]
    bars = left.barh(y, changed, height=0.55, color=BLUE)
    left.bar_label(bars, labels=[f"{n:,}".replace(",", " ") for n in changed], padding=5)
    left.set_title("Сколько клиентов сменили профиль", loc="left", fontsize=11)
    left.set_yticks(y, [number(k) for k in table.index])
    left.set_ylabel("Порог вероятности покупки")
    left.invert_yaxis()

    bars = right.barh(y, total, height=0.55, color="#e1e6eb", label="Вошли при новом пороге")
    right.barh(y, same, height=0.55, color=COLORS["Отталкиваемые"], label="Были в ней при пороге 0,50")
    right.bar_label(bars, labels=[f"{n} из {m}" for n, m in zip(same, total)], padding=5)
    right.set_title("Состав группы «отталкиваемые»", loc="left", fontsize=11)
    right.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9)
    for ax in (left, right):
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.32)
    fig.suptitle("Как изменятся профили, если сдвинуть порог с 0,50")
    fig.tight_layout()
    plt.show()


def calibration_plot(table):
    """В первой десятой части списка находятся клиенты с наибольшим прогнозом."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = table.index
    ax.axhline(0, color=GRAY, ls="--", lw=1)
    ax.vlines(x, table["Нижняя граница"], table["Верхняя граница"], color=GRAY, lw=2)
    ax.scatter(x, table["Разница, п.п."], color="#263d52", s=50, zorder=3,
               label="Разница конверсий и 95% ДИ")
    ax.plot(x, table["Прогноз R, п.п."], "s-", color=BLUE, lw=2, label="Средний прогноз R-learner")
    ax.set(xticks=x, xlabel="Децили по прогнозу R-learner (в первом — самые высокие прогнозы)",
           ylabel="Прирост конверсии, п.п.")
    ax.set_title("Прогноз и наблюдаемый uplift по децилям", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    plt.show()
