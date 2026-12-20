"""Charts for solution.ipynb. One style for every figure; inputs are the saved aggregate tables.
Colors follow the entity: Blend02 ranking - blue, Prob03 - orange, Blend12 - aqua, references - gray."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

BLUE, ORANGE, AQUA, RED = '#257de0', '#f47230', '#00b894', '#ec4647'
INK, INK2, GRID, AXIS, MUTED = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#b8b8b8'


def setup():
    plt.rcParams.update({
        'figure.dpi': 110, 'savefig.dpi': 200, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'font.family': 'sans-serif', 'font.size': 10, 'axes.titlesize': 11.5, 'axes.titleweight': 'bold',
        'axes.titlelocation': 'left', 'axes.titlepad': 10, 'axes.labelsize': 9.5,
        'axes.labelcolor': INK2, 'axes.edgecolor': AXIS, 'axes.linewidth': 1,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'grid.linestyle': '-', 'axes.axisbelow': True,
        'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'xtick.major.size': 0, 'ytick.major.size': 0, 'text.color': INK,
        'lines.linewidth': 2, 'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round',
        'legend.frameon': False, 'legend.fontsize': 9, 'figure.constrained_layout.use': True,
    })


def num(x, d=0):
    """Russian number style: thin space for thousands, comma for decimals, true minus."""
    if round(x, d) == 0:
        x = 0.0
    s = f'{x:,.{d}f}'.replace(',', '\u2009').replace('.', ',')
    return s.replace('-', '\u2212')


def axis_format(ax, which='y', d=None):
    def f(v, _):
        digits = d if d is not None else (0 if abs(v) >= 100 or float(v).is_integer() else len(f'{v:g}'.split('.')[-1]))
        return num(v, digits)
    (ax.yaxis if which == 'y' else ax.xaxis).set_major_formatter(FuncFormatter(f))


def subtitle(ax, text):
    ax.text(0, 1.0, text, transform=ax.transAxes, fontsize=9, color=INK2, va='bottom', ha='left')


def figure_title(fig, title, sub):
    fig.suptitle(title, x=0.01, ha='left', fontsize=11.5, fontweight='bold', color=INK)
    fig.text(0.01, 0.905, sub, ha='left', fontsize=9, color=INK2)


def hyper(grid, chosen='wide16_7', trees=180):
    """Hyperparameter influence as small multiples: one panel per configuration, shared NDCG axis."""
    runs = grid.groupby('run')[['depth', 'lr', 'l2']].first().sort_values(['depth', 'lr'])
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), sharey=True, constrained_layout=False)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.11, wspace=0.08, hspace=0.55)
    lo, hi = grid.ndcg.min(), grid.ndcg.max()
    for ax, (run, p) in zip(axes.flat, runs.iterrows()):
        g = grid[grid.run == run].sort_values('trees')
        main = run == chosen
        color = BLUE if main else INK2
        ax.plot(g.trees, g.ndcg, '-o', color=color, lw=2 if main else 1.5, ms=6 if main else 5, mec='white', mew=1.5)
        ax.set_xscale('log')
        ax.set_xticks(g.trees, [str(t) for t in g.trees])
        ax.minorticks_off()
        ax.set_xlim(g.trees.min() / 1.35, g.trees.max() * 1.35)
        ax.set_ylim(lo - 0.0006, hi + 0.0009)
        ax.set_title(f'глубина {int(p.depth)}, шаг {num(p.lr, 3).rstrip("0")}, l2 {int(p.l2)}', fontsize=9.5, pad=6,
                     color=INK if main else INK2, fontweight='bold' if main else 'normal')
        if main:
            pick = g[g.trees == trees].iloc[0]
            ax.annotate(f'выбрано: {trees}\nNDCG {num(pick.ndcg, 4)}', (pick.trees, pick.ndcg), xytext=(0, -30),
                        textcoords='offset points', ha='center', fontsize=8.5, color=INK,
                        arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
    for ax in axes[:, 0]:
        axis_format(ax, 'y', 3)
    fig.supxlabel('Число деревьев в контрольной точке (логарифмическая шкала)', fontsize=9.5, color=INK2, y=0.01)
    fig.supylabel('NDCG на проверке, 17–19 сентября', fontsize=9.5, color=INK2, x=0.005)
    figure_title(fig, 'QuerySoftMax: восемь конфигураций глубины, шага и регуляризации',
                 'Разброс по всей сетке меньше 0,006 NDCG; выбран максимум на проверке (синим)')
    return fig


def ladder(t):
    """Dev and test NDCG for every model: dots on one axis, no truncated bars."""
    t = t.sort_values('test_ndcg')
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hlines(y, t.test_ndcg, t.dev_ndcg, color=GRID, lw=2, zorder=1)
    ax.scatter(t.dev_ndcg, y, s=55, color=MUTED, edgecolor='white', lw=1.5, zorder=3, label='проверка, 17–19 сентября')
    ax.scatter(t.test_ndcg, y, s=70, color=BLUE, edgecolor='white', lw=1.5, zorder=4, label='тест, val 22 и 24 сентября')
    for yi, v in zip(y, t.test_ndcg):
        ax.annotate(num(v, 4), (v, yi), xytext=(-8, 0), textcoords='offset points', ha='right', va='center', fontsize=8.5)
    ax.set_yticks(y, t.index)
    ax.get_yticklabels()[-1].set_fontweight('bold')
    ax.grid(axis='y', visible=False)
    ax.set_xlim(0.26, 0.40)
    axis_format(ax, 'x', 2)
    ax.set_xlabel('NDCG, среднее по лентам')
    ax.legend(loc='lower right')
    ax.set_title('Лестница качества: от случайного порядка к смеси', pad=22)
    subtitle(ax, 'Смесь первая и на проверке, и на тесте; на тесте NDCG ниже у всех моделей')
    return fig


def economics(e):
    """Money per 1000 feeds for every policy; bars from zero, values at the tips."""
    e = e.sort_values('rub_1000')
    colors = [ORANGE if p == 'Prob03' else AQUA if p == 'Blend12' else MUTED for p in e.index]
    names = {'Random12': 'Случайно, 12 мест', 'Category12': 'Категории, 12 мест', 'RandomLength': 'Случайно, K по длине',
             'RandomSameSize': 'Случайно, K от Prob03', 'Blend12': 'Blend12: смесь, 12 мест', 'Prob03': 'Prob03: смесь, K по ленте'}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(e))
    ax.barh(y, e.rub_1000, height=0.55, color=colors, zorder=2)
    ax.axvline(0, color=AXIS, lw=1, zorder=3)
    span = e.rub_1000.max() - min(0, e.rub_1000.min())
    for yi, v in zip(y, e.rub_1000):
        ax.annotate(num(v), (v, yi), xytext=(5 if v >= 0 else -5, 0), textcoords='offset points',
                    ha='left' if v >= 0 else 'right', va='center', fontsize=8.5)
    ax.set_yticks(y, [names.get(p, p) for p in e.index])
    ax.grid(axis='y', visible=False)
    ax.set_xlim(min(0, e.rub_1000.min()) - 0.18 * span, e.rub_1000.max() + 0.16 * span)
    axis_format(ax, 'x', 0)
    ax.set_xlabel('Условные ₽ на 1000 лент: 100 ₽ за метку в блоке минус 4 ₽ за место')
    ax.set_title('Экономика на тесте: шесть правил показа', pad=22)
    gain = e.loc['Prob03', 'rub_1000'] - e.loc[['Blend12', 'RandomLength'], 'rub_1000']
    subtitle(ax, f'Prob03 на {num(gain.Blend12)} ₽ выше Blend12 и на {num(gain.RandomLength)} ₽ выше '
                 'решения без модели (RandomLength)')
    return fig


def money_k(curve, cost, price=4):
    """Fixed K versus the per-feed rule (left) and sensitivity to the price of a place (right)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    c = curve[curve.cost == price]
    row = cost.set_index('cost').loc[price]
    a.plot(c.K, c.rub_1000, color=BLUE, lw=2, zorder=3)
    best = c.loc[c.rub_1000.idxmax()]
    a.scatter([best.K], [best.rub_1000], s=60, color=BLUE, edgecolor='white', lw=1.5, zorder=4)
    a.annotate(f'лучшее постоянное K = {int(best.K)}\n{num(best.rub_1000)} ₽', (best.K, best.rub_1000),
               xytext=(best.K + 3, -0.33 * best.rub_1000), textcoords='data', fontsize=8.5, va='center',
               arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8, shrinkB=5))
    a.axhline(row.prob03, color=ORANGE, lw=2, zorder=3)
    a.annotate(f'Prob03, K по ленте: {num(row.prob03)}', (30, row.prob03), xytext=(0, 6), textcoords='offset points',
               ha='right', fontsize=8.5)
    a.axhline(row.hindsight_K, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=2)
    a.annotate(f'тот же порядок, K по фактическим меткам: {num(row.hindsight_K)}', (30, row.hindsight_K),
               xytext=(0, -13), textcoords='offset points', ha='right', fontsize=8.5, color=INK2)
    a.axhline(0, color=AXIS, lw=1)
    a.set(xlabel='K: одно число мест для всех лент', ylabel='Условные ₽ на 1000 лент', xlim=(0, 30.5))
    axis_format(a, 'y', 0)
    a.set_title(f'Цена места {price} ₽: постоянное K против K по ленте', pad=22)
    subtitle(a, 'Синяя линия — смесь Blend02 с одинаковым K во всех лентах')
    series = [('prob03', ORANGE, 'Prob03'), ('best_fixed', BLUE, 'лучшее постоянное K'), ('blend12', AQUA, 'Blend12')]
    for col, color, name in series:
        b.plot(cost.cost, cost[col], '-o', color=color, ms=6, mec='white', mew=1.5)
        b.annotate(name, (cost.cost.iloc[-1], cost[col].iloc[-1]), xytext=(8, 0), textcoords='offset points',
                   va='center', fontsize=8.5)
    b.axhline(0, color=AXIS, lw=1)
    b.set_xticks(cost.cost, [f'{c:g} ₽' for c in cost.cost])
    b.set_xlim(cost.cost.min() - 0.3, cost.cost.max() + 2.2)
    b.set(xlabel='Цена одного места', ylabel='Условные ₽ на 1000 лент')
    axis_format(b, 'y', 0)
    b.set_title('Чувствительность к цене места', pad=22)
    subtitle(b, 'Правило пересчитывает K под цену; постоянное K выбрано по тесту')
    return fig


def calibration(cal, place):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    top = max(cal.predicted.max(), cal.actual.max()) * 1.08
    a.plot([0, top], [0, top], color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    a.annotate('идеальная калибровка', (top * 0.72, top * 0.72), xytext=(-8, 4), textcoords='offset points',
               fontsize=8.5, color=INK2, ha='right', va='bottom')
    a.plot(cal.predicted, cal.actual, '-o', color=ORANGE, ms=6, mec='white', mew=1.5, zorder=3)
    a.set(xlim=(0, top), ylim=(0, top), xlabel='Средний прогноз Prob03 в дециле', ylabel='Фактическая доля меток')
    axis_format(a, 'x', 2)
    axis_format(a, 'y', 2)
    a.set_title('Калибровка Prob03 на тесте', pad=22)
    subtitle(a, f'10 децилей, {num(cal.pairs.sum())} мест в первых 30; завышение не больше 9%')
    b.plot(place.place, place.actual, color=BLUE, lw=2, label='факт')
    b.plot(place.place, place.predicted, color=ORANGE, lw=2, label='прогноз Prob03')
    b.set(xlabel='Место после сортировки смесью', ylabel='Доля мест с меткой', xlim=(0.5, 30.5))
    b.set_xticks([1, 5, 10, 15, 20, 25, 30])
    axis_format(b, 'y', 2)
    b.legend(loc='upper right')
    b.set_title('Прогноз и факт по местам 1–30', pad=22)
    subtitle(b, 'Вероятность метки падает с 10% на первом месте до 2% на тридцатом')
    return fig


def segments(seg):
    s = seg[seg.by == 'length']
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    y = np.arange(len(s))[::-1]
    a.hlines(y, s.random, s.ndcg, color=GRID, lw=2)
    a.scatter(s.random, y, s=55, color=MUTED, edgecolor='white', lw=1.5, zorder=3, label='случайный порядок')
    a.scatter(s.ndcg, y, s=70, color=BLUE, edgecolor='white', lw=1.5, zorder=4, label='смесь Blend02')
    a.set_yticks(y, s.group)
    a.set_ylabel('Кандидатов в ленте')
    a.grid(axis='y', visible=False)
    a.set_xlim(0.15, 0.62)
    axis_format(a, 'x', 2)
    a.set_xlabel('NDCG, среднее по лентам')
    a.legend(loc='lower right')
    a.set_title('Качество порядка по длине ленты', pad=22)
    subtitle(a, 'Смесь выше случайного порядка в каждой группе длины')
    w = 0.4
    x = np.arange(len(s))
    b.bar(x - w / 2 - 0.01, s.prob03, w, color=ORANGE, label='Prob03', zorder=2)
    b.bar(x + w / 2 + 0.01, s.blend12, w, color=AQUA, label='Blend12', zorder=2)
    b.axhline(0, color=AXIS, lw=1, zorder=3)
    for xi, v1, v2 in zip(x, s.prob03, s.blend12):
        for dx, v in ((-w / 2 - 0.01, v1), (w / 2 + 0.01, v2)):
            b.annotate(num(v / 1000, 1), (xi + dx, v), xytext=(0, 3 if v >= 0 else -3), textcoords='offset points',
                       ha='center', va='bottom' if v >= 0 else 'top', fontsize=8)
    low, high = min(0, s.blend12.min(), s.prob03.min()), max(s.blend12.max(), s.prob03.max())
    b.set_ylim(low - 0.12 * (high - low), high + 0.1 * (high - low))
    b.set_xticks(x, s.group)
    b.set_xlabel('Кандидатов в ленте')
    b.grid(axis='x', visible=False)
    axis_format(b, 'y', 0)
    b.set_ylabel('Условные ₽ на 1000 лент')
    b.legend(loc='upper right')
    b.set_title('Деньги по длине ленты, цена места 4 ₽', pad=22)
    subtitle(b, 'Над столбцами — тыс. ₽; в длинных лентах Prob03 не теряет денег')
    return fig


def importance(imp):
    imp = imp.sort_values('drop')
    y = np.arange(len(imp))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(y, imp['drop'], height=0.5, color=BLUE, zorder=2)
    ax.hlines(y, imp['min'], imp['max'], color=INK2, lw=1.2, zorder=3)
    for yi, v, hi in zip(y, imp['drop'], imp['max']):
        ax.annotate(num(v, 4), (max(v, hi), yi), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8.5)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(y, imp.group)
    ax.grid(axis='y', visible=False)
    ax.set_xlim(min(0, imp['min'].min()) * 1.3, imp['max'].max() * 1.25)
    axis_format(ax, 'x', 3)
    ax.set_xlabel('Падение NDCG смеси при перемешивании группы внутри ленты')
    ax.set_title('Важность групп признаков: 600 лент проверки', pad=22)
    subtitle(ax, 'Столбец — среднее по 5 перестановкам, линия — от минимума до максимума')
    return fig


def shapley(local, groups):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (_, r) in zip(axes, local.iterrows()):
        v = r[groups].astype(float).to_numpy()
        y = np.arange(len(groups))[::-1]
        ax.barh(y, v, height=0.5, color=[BLUE if x >= 0 else RED for x in v], zorder=2)
        ax.axvline(0, color=AXIS, lw=1, zorder=3)
        for yi, x in zip(y, v):
            right = round(x, 2) >= 0
            ax.annotate(num(x, 2), (x, yi), xytext=(5 if right else -5, 0), textcoords='offset points',
                        ha='left' if right else 'right', va='center', fontsize=8.5)
        ax.set_yticks(y, groups)
        ax.grid(axis='y', visible=False)
        lim = max(abs(v).max(), 0.1) * 1.35
        ax.set_xlim(-lim * 0.45, lim)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        axis_format(ax, 'x', 1)
        ax.set_xlabel('Вклад в балл относительно среднего по ленте')
        kind = 'верный прогноз: у лидера есть метка' if r.label == 1 else 'ошибка: у лидера метки нет'
        ax.set_title(f'Лента из {int(r.length)} кандидатов', pad=22)
        subtitle(ax, f'{kind}; балл {num(r.score, 2)} при среднем {num(r.reference, 2)}')
    return fig
