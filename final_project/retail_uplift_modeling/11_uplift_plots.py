"""Сравнение моделей части 2 по прогнозам вне обучения."""
from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np

from x5_utils import uplift_score

UPLIFT = import_module("10_uplift_models").UPLIFT
BLUE, ORANGE, GRAY = "#257de0", "#e76d2b", "#666666"


def number(value):
    return f"{value:.2f}".replace(".", ",")


def coverage_plot(scores, t, y):
    rates = range(10, 101, 5)
    colors = [GRAY, ORANGE, "#17836c", "#8354a6", "#a34660"]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axvline(30, color=GRAY, ls=":", lw=1)
    for i, (name, pred) in enumerate(scores.items()):
        color = BLUE if name.startswith("R-learner") else colors[i % len(colors)]
        effect = [100 * uplift_score(pred, t, y, k / 100) for k in rates]
        at30 = effect[rates.index(30)]
        label = name if len(scores) <= 3 else f"{name} ({number(at30)} при 30%)"
        ax.plot(rates, effect, label=label, color=color, lw=2)
        ax.scatter(30, at30, color=color, zorder=3)
        if len(scores) <= 3:
            offset = (8, 8) if i == len(scores) - 1 else (-8, -15)
            ax.annotate(number(at30), (30, at30), offset, textcoords="offset points",
                        color=color, ha="left" if offset[0] > 0 else "right", weight="bold")
    mean = 100 * (y[t == 1].mean() - y[t == 0].mean())
    ax.scatter(100, mean, color=GRAY, zorder=3)
    ax.annotate(f"В среднем\n{number(mean)}", (100, mean), (7, 0), textcoords="offset points",
                color=GRAY, va="center", fontsize=9)
    ax.set(xlabel="Доля клиентов в каждой группе, %", ylabel="Прирост конверсии, п.п.",
           xticks=rates[::2], xlim=(7, 111))
    ax.set_title("Эффект SMS при разном охвате", loc="left")
    ax.margins(y=0.1)
    if len(scores) <= 3:
        ax.legend(frameon=False, loc="upper right", fontsize=9)
    else:
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2, fontsize=9)
    fig.tight_layout()
    plt.show()


def gain_plot(curve, name, k=0.30):
    """По горизонтали доля общего списка, по вертикали накопленный эффект."""
    x, gain = 100 * curve.share, curve.gain
    at_k = np.interp(100 * k, x, gain)
    peak = gain.idxmax()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.fill_between(x, gain, color=BLUE, alpha=0.08)
    ax.plot(x, gain, color=BLUE, lw=2, label=name)
    ax.plot([0, 100], [0, gain.iloc[-1]], "--", color=GRAY, label="Случайный отбор в среднем")
    ax.vlines(100 * k, 0, at_k, color=BLUE, ls=":")
    ax.scatter([100 * k, x[peak]], [at_k, gain[peak]], color=[BLUE, ORANGE], zorder=3)
    ax.annotate(f"При охвате {100*k:g}%  ≈ {at_k:,.0f}".replace(",", " "),
                (100 * k, at_k), (-16, 29), textcoords="offset points", ha="center", color=BLUE)
    ax.annotate(f"Максимум  ≈ {gain[peak]:,.0f}".replace(",", " "),
                (x[peak], gain[peak]), (0, 12), textcoords="offset points", ha="right", color=ORANGE)
    ax.set(xlabel="Доля клиентов в общем списке, %", ylabel="Дополнительные покупатели",
           xticks=range(0, 101, 10), xlim=(-1, 102))
    ax.set_title("Ожидаемое число дополнительных покупателей при разном охвате", loc="left")
    ax.margins(y=0.13)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    plt.show()


def grid_plot(grid, t_table, ct_table):
    counts = sorted({n for _, n in grid})
    fig, axes = plt.subplots(1, len(counts), figsize=(9, 3.8), sharey=True)
    fig.suptitle("Влияние глубины и числа деревьев LightGBM на uplift@30%")
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, counts):
        idx = [i for i, (_, trees) in enumerate(grid) if trees == n]
        depths = [grid[i][0] for i in idx]
        for table, name, color in [(t_table, "T-learner", BLUE), (ct_table, "CT", ORANGE)]:
            scores = table[UPLIFT].iloc[idx]
            ax.plot(depths, scores, "o-", color=color, lw=2, label=name)
            for x, value in zip(depths, scores):
                ax.annotate(number(value), (x, value), (0, 9), textcoords="offset points",
                            ha="center", color=color, fontsize=9)
        ax.set(xticks=depths, xlabel="Глубина дерева", title=f"{n} деревьев")
        ax.margins(x=0.1, y=0.2)
    axes[0].set_ylabel(UPLIFT)
    axes[0].legend(frameon=False, loc="lower center", ncol=2, fontsize=9)
    fig.tight_layout()
    plt.show()


def feature_plot(table):
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.set_title("Как изменился uplift после замены профиля клиента признаками лояльности", loc="left", pad=30)
    for i, (a, b) in enumerate(table.values):
        ax.plot([a, b], [i, i], color="#cccccc", lw=3, zorder=1)
        for j, (value, color) in enumerate([(a, BLUE), (b, ORANGE)]):
            ax.scatter(value, i, color=color, s=60, label=table.columns[j] if i == 0 else None)
            right = (a >= b) == (j == 0)
            ax.annotate(number(value), (value, i), (8 if right else -8, 0), textcoords="offset points",
                        va="center", ha="left" if right else "right", color=color)
    ax.set(xlabel=UPLIFT, yticks=range(len(table)), yticklabels=table.index, ylim=(len(table) - 0.5, -0.5))
    ax.margins(x=0.16)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, borderaxespad=0)
    fig.tight_layout()
    plt.show()


LABELS = {
    "first_redeem_days": "Давность первого списания",
    "express_spent_mean": "Экспресс-баллы на чек",
    "express_spent_sum": "Всего списано экспресс-баллов",
    "regular_month": "Обычные баллы с 18 февраля",
    "spend_per_day": "Траты за день",
    "after_redeem_per_day": "Траты с первого списания / дни истории",
    "issue_days_ago": "Стаж карты",
    "age": "Возраст",
    "recency_days": "Дней с последней покупки",
    "n_trn": "Количество чеков",
    "spend_mean": "Средний чек",
    "n_trn_last14d": "Число чеков за 14 дней",
    "spend_last30d": "Траты за 30 дней",
}


def selection_plot(selected, candidates):
    counts = selected.explode().value_counts().reindex(candidates, fill_value=0)
    counts = counts.sort_values(ascending=False, kind="stable")
    fig, ax = plt.subplots(figsize=(9, 6.1))
    fig.suptitle("Какие признаки выбирала модель на каждом фолде")
    n = len(selected)
    for i, (name, count) in enumerate(counts.items()):
        for j, fields in enumerate(selected):
            used = name in fields
            ax.scatter(j, i, s=420, marker="s", color=BLUE if used else "#edf1f5")
            if used:
                ax.text(j, i, fields.index(name) + 1, ha="center", va="center", color="white")
        ax.text(n, i, f"{count} из {n}", ha="center", va="center", color=GRAY)
    ax.set(yticks=range(len(counts)), yticklabels=[LABELS[k] for k in counts.index],
           xticks=range(n + 1), xticklabels=[f"Фолд {k}" for k in selected.index] + ["Выбран"],
           xlim=(-0.5, n + 0.5), ylim=(len(counts) - 0.5, -0.5))
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6, labelsize=9)
    ax.spines[:].set_visible(False)
    ax.grid(False)
    fig.tight_layout()
    plt.show()


def gap_plot(table, best):
    data = table.drop(index=best).sort_values("Разница, п.п.")
    fig, ax = plt.subplots(figsize=(10.5, 0.36 * len(data) + 1.6))
    fig.suptitle("Разница в uplift@30% между R-learner и другими моделями")
    ax.axvline(0, color=ORANGE, ls="--", lw=1.5)
    for i, (_, row) in enumerate(data.iterrows()):
        gap = row["Разница, п.п."]
        lo, hi = row["Нижняя граница"], row["Верхняя граница"]
        color = BLUE if lo > 0 else GRAY
        ax.plot([lo, hi], [i, i], lw=3, color=color, alpha=0.65)
        ax.scatter(gap, i, color=color, edgecolor="white", zorder=3)
        ax.text(1.02, i, f"{number(gap)}   [{number(lo)}; {number(hi)}]",
                transform=ax.get_yaxis_transform(), va="center", color=color, fontsize=9)
    ax.text(1.02, 1.02, "Разница и 95% ДИ, п.п.", transform=ax.transAxes, fontsize=9)
    ax.set(yticks=range(len(data)), yticklabels=data.index, ylim=(len(data) - 0.5, -0.5),
           xlabel="Uplift@30% у R-learner (13 признаков, 50 деревьев) минус результат другой модели, п.п.")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelsize=9)
    fig.tight_layout()
    plt.show()


def format_results(table):
    """Единицы измерения и округление меняем только при выводе."""
    table = table.copy()
    if "Нижняя граница" in table:
        lo, hi = table.pop("Нижняя граница"), table.pop("Верхняя граница")
        table["95% ДИ, п.п."] = [f"[{number(a)} … {number(b)}]" for a, b in zip(lo, hi)]
    peaks = []
    if "Uplift_max" in table:
        for col in table.filter(regex="^Uplift@"):
            table.rename(columns={col: col.replace("Uplift", "CG") + ", чел."}, inplace=True)
        table.rename(columns={"Uplift_max": "Макс. CG, чел."}, inplace=True)
        peaks = list(table.columns.drop("Охват в максимуме, %"))
    names = {UPLIFT: "Uplift X5 @30%, п.п.", "AUUC × 100": "AUUC / N × 100",
             "Время, с/фолд": "Обучение фолда, с"}
    table = table.rename(columns=names)
    areas = [c for c in ["AUUC / N × 100", "Qini × 100", "Охват в максимуме, %", "Δ uplift@30%, п.п."] if c in table]
    style = table.style.format(precision=2, decimal=",", thousands=" ", na_rep="—")
    if areas:
        style.format(precision=3, decimal=",", subset=areas)
    scores = [names[UPLIFT], "OOF, п.п.", "Valid, п.п.", "AUUC / N × 100", "Qini × 100"]
    peaks += [c for c in scores if c in table]
    deltas = [c for c in table if c.startswith("Δ ") and "uplift" not in c]
    if deltas:
        style.format(precision=4, decimal=",", subset=deltas)
    if peaks:
        style.highlight_max(subset=peaks, props="font-weight:bold;background:#dcecff;color:#14375b")
    if "Модель" in table:
        style.hide(axis="index")
    return style


def split_plot(groups, counts, total):
    """Строки обозначают группы кампании, ширина столбцов — долю клиентов."""
    fig, ax = plt.subplots(figsize=(10.5, 5))
    ax.set(xlim=(-18, 100), ylim=(-0.1, 6.2))
    ax.axis("off")

    def fmt(n):
        return f"{n:,}".replace(",", " ")

    def box(x, y, w, text, color, size=11):
        ax.add_patch(plt.Rectangle((x, y), w, 0.77, fc=color, alpha=0.15))
        ax.text(x + w / 2, y + 0.385, text, ha="center", va="center", fontsize=size)

    labeled = groups["Всего"].sum()
    share = 100 * labeled / total
    ax.text(-1, 5.56, f"Все клиенты\n{fmt(total)}", ha="right", va="center", weight="bold")
    box(0, 5.17, share, f"С разметкой  ·  {fmt(labeled)}", BLUE)
    box(share + 0.4, 5.17, 99.6 - share, f"Без разметки  ·  {fmt(total - labeled)}", GRAY)
    ax.fill([0, share, 100, 0], [5.17, 5.17, 4.52, 4.52], color=BLUE, alpha=0.05, lw=0)

    ax.text(-1, 4.13, "Группы заданы\nдо разбиения", ha="right", va="center", color=GRAY)
    widths = 100 * groups["Всего"] / labeled
    rows = [("С SMS", 2.92, BLUE), ("Контроль", 2.08, ORANGE)]
    for group, y, color in rows:
        ax.text(-1, y + 0.38, f"{group}\n{fmt(groups[group].sum())}",
                ha="right", va="center", color=color, weight="bold")
    x = 0
    for part, w in widths.items():
        ax.text(x + w / 2, 4.13, f"{part}  ·  {w:.0f}%\n{fmt(groups.loc[part, 'Всего'])}",
                ha="center", va="center", weight="bold")
        for group, y, color in rows:
            box(x, y, w - 0.38, fmt(groups.loc[part, group]), color)
        x += w

    dev = 100 - widths["test"]
    ax.text(dev / 2, 1.53, f"train + valid  ·  {fmt(counts['Всего'].sum())}  ·  {len(counts)} фолдов",
            ha="center", weight="bold")
    ax.text(-1, 0.67, "OOF-прогнозы", ha="right", va="center", weight="bold")
    w = dev / len(counts)
    for i, n in enumerate(counts["Всего"]):
        box(w * i, 0.28, w - 0.38, f"Фолд {i + 1}\n{fmt(n)}", BLUE, 10)
    ax.plot([dev, dev], [0.27, 1.95], ls=":", color=GRAY)
    ax.text(dev + widths["test"] / 2, 1, "Тест только\nдля итоговой\nоценки", ha="center", va="center")
    fig.tight_layout()
    plt.show()


def stability_plot(table):
    """Каждый отрезок соединяет оценки двух моделей на одном разбиении."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(table))
    for j, (a, b) in enumerate(table.to_numpy()):
        ax.plot([a, b], [j, j], color="#bbc5ce", lw=2)
        for x, other, color in [(a, b, BLUE), (b, a, ORANGE)]:
            dx = 9 if x > other else -9
            ax.annotate(number(x), (x, j), (dx, 0), textcoords="offset points", color=color,
                        ha="left" if dx > 0 else "right", va="center")
    for col, color in zip(table, [BLUE, ORANGE]):
        ax.scatter(table[col], y, color=color, label=col, zorder=3, s=56)
    ax.set(yticks=y, yticklabels=[f"Seed {i}" for i in table.index], xlabel="Uplift X5 @30%, п.п.")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15, y=0.13)
    ax.set_title("Как меняется оценка R-learner на пяти разбиениях", loc="left", pad=29)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2, borderaxespad=0)
    fig.tight_layout()
    plt.show()


def group_plot(table):
    """Положительная разница означает, что без этих признаков uplift снизился."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    y = np.arange(len(table))
    together = table.index.isin(["Оба показателя списаний", "Три признака визитов"])
    colors = np.where(together, BLUE, GRAY)
    ax.hlines(y, table["Нижняя граница"], table["Верхняя граница"], color=colors, lw=2)
    delta = table["Δ uplift@30%, п.п."]
    ax.scatter(delta, y, color=colors, edgecolor="white", s=65, zorder=3)
    for i, effect in enumerate(delta):
        if together[i]:
            ax.annotate(number(effect), (effect, i), (0, 7), textcoords="offset points",
                        color=BLUE, ha="center", weight="bold")
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.margins(y=0.1)
    ax.set_title("Как меняется uplift@30% при исключении признаков по одному и вместе", loc="left")
    ax.set_xlabel("Uplift@30% полной модели минус результат без указанных признаков, п.п. (95% ДИ)")
    fig.tight_layout()
    plt.show()
