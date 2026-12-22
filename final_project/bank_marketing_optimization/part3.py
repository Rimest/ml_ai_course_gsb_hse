"""Development-only analysis for the frozen Random Forest / 20% call policy."""

import math
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import part1 as protocol
from evaluate_oof import evaluate, load_dev, validate_oof

POLICY = "forest"
FRACTION = 0.20
FOREST_PARAMS = dict(n_estimators=300, min_samples_leaf=100, max_features="sqrt",
                     n_jobs=1, random_state=protocol.SEED)
BIN_EDGES = [0, .025, .05, .075, .10, .15, .20, .30, .50, .75, 1]
BOOTSTRAP_REPLICATES = 20_000
BACKGROUND_SIZE = 32


def load_inputs(archive, artifacts=Path("artifacts")):
    dev = load_dev(archive, protocol)
    validation, bounds, scores = validate_oof(artifacts, dev, protocol)
    return dev, validation, bounds, scores


def fit_forest(dev, stop):
    """Reconstruct the frozen forest independently of the training notebook."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    numeric = ["age", "previous"]
    categoricals = [field for field in protocol.MODEL_FIELDS if field not in numeric]
    preprocessing = ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categoricals),
    ])
    model = make_pipeline(preprocessing, RandomForestClassifier(**FOREST_PARAMS))
    train = pd.DataFrame(protocol.make_features(dev[:stop]))
    model.fit(train, [row["y"] for row in dev[:stop]])
    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected class order for the forest")
    return model, train


def reproduce_oof(dev, bounds, supplied_scores):
    """Refit the chosen forest in each OOF window with the frozen settings."""
    rows = []
    for window, (lower, upper) in enumerate(bounds, 1):
        model, _ = fit_forest(dev, lower)
        frame = pd.DataFrame(protocol.make_features(dev[lower:upper]))
        actual = model.predict_proba(frame)[:, 1]
        validation = dev[lower:upper]
        ids = [row["row_id"] for row in validation]
        original = {row_id: supplied_scores[POLICY][row_id] for row_id in ids}
        supplied = np.array(list(original.values()))
        errors = np.abs(actual - supplied)
        refit = dict(zip(ids, actual, strict=True))
        original_result = protocol.evaluate_policy(validation, original, FRACTION)
        refit_result = protocol.evaluate_policy(validation, refit, FRACTION)
        rows.append(dict(window=window, rows=len(frame), max_abs_error=errors.max(),
                         matches_within_1e_10=errors.max() <= 1e-10,
                         supplied_j=original_result["value"], reproduced_j=refit_result["value"]))
    return pd.DataFrame(rows)


def budget_matrix(dev, validation, bounds, scores):
    scopes = {f"window_{i}": dev[lower:upper] for i, (lower, upper) in enumerate(bounds, 1)}
    scopes["combined"] = validation
    matrix = pd.DataFrame(row for name, rows in scopes.items() for row in evaluate(rows, scores, name, protocol))
    return matrix


def selected_ids(queue, scores):
    k = int(Fraction(str(FRACTION)) * len(queue))
    return set(sorted(
        (row["row_id"] for row in queue),
        key=lambda row_id: (-scores[row_id], protocol._tie_key(row_id), row_id),
    )[:k])


def queue_results(dev, bounds, scores):
    results = []
    for window, (lower, upper) in enumerate(bounds, 1):
        for number, queue in enumerate(protocol._queues(dev[lower:upper]), 1):
            ids = {row["row_id"] for row in queue}
            forest = {row_id: scores[POLICY][row_id] for row_id in ids}
            history = protocol.segment_scores(queue)
            model = protocol.evaluate_policy(queue, forest, FRACTION)
            baseline = protocol.evaluate_policy(queue, history, FRACTION)
            random = protocol.evaluate_policy(queue, fraction=FRACTION)
            chosen = selected_ids(queue, forest)
            assert sum(r["y"] for r in queue if r["row_id"] in chosen) == model["deposits"]
            results.append(dict(
                window=window, queue=number, month=queue[0]["month"],
                calls=model["calls"], deposits=model["deposits"],
                random_deposits=random["deposits"], delta_random=model["value"] - random["value"],
                delta_history=model["value"] - baseline["value"], selected=chosen,
            ))
    return pd.DataFrame(results)


def paired_bootstrap(queues):
    """Resample matching policies together at queue level, within each window."""
    rng = np.random.default_rng(protocol.SEED)
    columns = ["delta_history", "delta_random", "deposits", "random_deposits"]
    totals = np.zeros((BOOTSTRAP_REPLICATES, len(columns)))
    for _, window in queues.groupby("window", sort=True):
        values = window[columns].to_numpy(dtype=float)
        sampled = rng.integers(len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
        totals += values[sampled].sum(axis=1)
    point = queues[columns].sum()
    lift = totals[:, 2] / totals[:, 3]
    draws = [totals[:, 0], totals[:, 1], lift]
    return pd.DataFrame([
        dict(metric=metric, point=value, low=np.quantile(draw, .025), high=np.quantile(draw, .975))
        for metric, value, draw in zip(
            ["J леса − J истории, €", "J леса − J случайного отбора, €", "Lift к случайному"],
            [point.iloc[0], point.iloc[1], point.iloc[2] / point.iloc[3]], draws,
        )
    ])


def make_diagnostics(dev, bounds, queues, scores):
    selected = set().union(*queues["selected"])
    frames = []
    for number, (lower, upper) in enumerate(bounds, 1):
        frame = pd.DataFrame(dev[lower:upper])
        frame["window"] = number
        frame["score"] = frame.row_id.map(scores[POLICY])
        frame["called"] = frame.row_id.isin(selected)
        known_history = {r["poutcome"] for r in dev[:lower]}
        frame["poutcome_seen_at_fit"] = frame.poutcome.isin(known_history)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    frame["age_group"] = pd.cut(frame.age, [0, 29, 39, 49, 59, np.inf],
                                labels=["до 30", "30–39", "40–49", "50–59", "60+"])
    frame["score_bin"] = pd.cut(frame.score, BIN_EDGES, include_lowest=True)
    frame["squared_error"] = (frame.score - frame.y) ** 2

    windows = frame.groupby("window").agg(
        n=("row_id", "size"), observed_rate=("y", "mean"), mean_score=("score", "mean"),
        brier=("squared_error", "mean"), history_rate=("previous", lambda s: s.gt(0).mean()),
    )
    windows["brier_hindsight_constant"] = windows.observed_rate * (1 - windows.observed_rate)
    reliability = frame.groupby(["window", "score_bin"], observed=True).agg(
        n=("row_id", "size"), observed_rate=("y", "mean"), mean_score=("score", "mean"),
    ).reset_index()

    def subgroup(field):
        data = frame.assign(selected_positive=frame.called & frame.y.eq(1))
        grouped = data.groupby(["window", field], observed=True).agg(
            n=("row_id", "size"), deposits=("y", "sum"), called=("called", "sum"),
            captured=("selected_positive", "sum"), mean_score=("score", "mean"),
        )
        grouped["fp"] = grouped.called - grouped.captured
        grouped["fn"] = grouped.deposits - grouped.captured
        grouped["call_rate"] = grouped.called / grouped.n
        grouped["precision"] = grouped.captured / grouped.called.replace(0, np.nan)
        grouped["recall"] = grouped.captured / grouped.deposits.replace(0, np.nan)
        return grouped

    history = subgroup("poutcome").join(
        frame.groupby(["window", "poutcome"]).poutcome_seen_at_fit.all().rename("seen_at_fit")
    )
    age = subgroup("age_group")
    age["enough_data"] = age.n.ge(100) & age.deposits.ge(20)
    return windows, reliability, history, age


def explain_window_two(dev, bounds, supplied_scores):
    """Exact Shapley values for nine raw features over a fixed empirical background."""
    lower, upper = bounds[1]
    model, train = fit_forest(dev, lower)
    background = train.sample(n=BACKGROUND_SIZE, random_state=protocol.SEED).reset_index(drop=True)
    original = supplied_scores[POLICY]
    ids = range(lower, upper)
    examples = {"высокий": max(ids, key=original.__getitem__), "низкий": min(ids, key=original.__getitem__)}
    fields = list(train.columns)
    n = len(fields)
    masks = [sum(1 << i for i in coalition) for size in range(n + 1)
             for coalition in combinations(range(n), size)]
    weights = [1 / (n * math.comb(n - 1, size)) for size in range(n)]
    contributions, checks = [], []
    for name, row_id in examples.items():
        row = dev[row_id]
        scenarios = pd.concat([
            background.assign(**{field: row[field] for i, field in enumerate(fields) if mask & (1 << i)})
            for mask in masks
        ], ignore_index=True)
        predictions = model.predict_proba(scenarios)[:, 1].reshape(len(masks), BACKGROUND_SIZE).mean(axis=1)
        values = dict(zip(masks, predictions))
        full = (1 << n) - 1
        effects = {
            field: sum(
                weights[mask.bit_count()] * (values[mask | (1 << i)] - values[mask])
                for mask in masks if not mask & (1 << i)
            )
            for i, field in enumerate(fields)
        }
        actual = model.predict_proba(pd.DataFrame(protocol.make_features([row])))[0, 1]
        assert math.isclose(values[full], actual, abs_tol=1e-12)
        assert math.isclose(values[0] + sum(effects.values()), values[full], abs_tol=1e-12)
        checks.append(dict(example=name, row_id=row_id, base=values[0], supplied_score=original[row_id],
                           reconstructed_score=values[full],
                           sum_contributions=sum(effects.values())))
        contributions.extend(dict(example=name, feature=field, value=row[field], shap=effect)
                             for field, effect in effects.items())
    return pd.DataFrame(checks), pd.DataFrame(contributions)


def plot_budget(matrix):
    import matplotlib.pyplot as plt

    names = {"logreg": "Логрег", "forest": "Случайный лес", "catboost": "CatBoost",
             "history": "По истории", "random": "Случайно"}
    titles = {"window_1": "Окно 1 · ноябрь", "window_2": "Окно 2 · декабрь, март, апрель",
              "combined": "Оба окна"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    for ax, (scope, title) in zip(axes, titles.items()):
        for model, group in matrix.loc[matrix.scope.eq(scope)].groupby("policy", sort=False):
            ax.plot(group.fraction * 100, group.value, marker="o", label=names[model],
                    linewidth=2.8 if model == POLICY else 1.2)
        ax.axhline(0, color="grey", linewidth=.7)
        ax.set(title=title, xlabel="Доля обзвона, %", xticks=[0, 5, 10, 15, 20])
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("J, €")
    axes[-1].legend(fontsize=8, loc="upper left")
    return fig


def plot_calibration(reliability):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="Идеальная калибровка")
    for window, group in reliability.groupby("window"):
        ax.scatter(group.mean_score, group.observed_rate, s=np.sqrt(group.n) * 5,
                   alpha=.75, label=f"Окно {window}")
    upper = min(1, max(.3, reliability[["observed_rate", "mean_score"]].max().max() + .06))
    ax.set(xlim=(0, upper), ylim=(0, upper), xlabel="Средний прогноз в интервале",
           ylabel="Фактическая доля депозитов", title="Калибровка OOF · размер точки отражает число строк")
    ax.legend()
    return fig


def plot_explanations(contributions):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, layout="constrained")
    for ax, (name, group) in zip(axes, contributions.groupby("example", sort=False)):
        group = group.sort_values("shap")
        ax.barh(group.feature, group.shap * 100, color=np.where(group.shap >= 0, "#287b73", "#b46533"))
        ax.axvline(0, color="grey", linewidth=.7)
        ax.set(title=f"Пример · {name} скор", xlabel="Вклад в скор, п. п.")
    return fig


PERMUTATION_REPEATS = 20


def forest_diagnostics(dev, bounds):
    """Compare in-sample and future performance using one frozen forest per window."""
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import average_precision_score, roc_auc_score

    if len(dev) != protocol.VALIDATION_END or list(bounds) != [
        (protocol.TRAIN_END, 27_680), (27_680, protocol.VALIDATION_END)
    ]:
        raise ValueError("Expected the two agreed development windows only")
    quality, importance = [], []
    for window, (lo, hi) in enumerate(bounds, start=1):
        model, train = fit_forest(dev, lo)
        valid = pd.DataFrame(protocol.make_features(dev[lo:hi]))
        y_train = np.array([r["y"] for r in dev[:lo]])
        y_valid = np.array([r["y"] for r in dev[lo:hi]])
        train_score = model.predict_proba(train)[:, 1]
        valid_score = model.predict_proba(valid)[:, 1]
        quality.append(dict(
            window=window, train_n=lo, valid_n=hi-lo,
            train_rate=y_train.mean(), valid_rate=y_valid.mean(),
            train_ap=average_precision_score(y_train, train_score),
            valid_ap=average_precision_score(y_valid, valid_score),
            train_auc=roc_auc_score(y_train, train_score),
            valid_auc=roc_auc_score(y_valid, valid_score),
        ))
        # Permute original columns, before one-hot encoding.
        result = permutation_importance(
            model, valid, y_valid, scoring="average_precision",
            n_repeats=PERMUTATION_REPEATS, random_state=protocol.SEED + window, n_jobs=1,
        )
        for field, avg, sd in zip(valid.columns, result.importances_mean,
                                  result.importances_std, strict=True):
            importance.append(dict(window=window, feature=field, drop=avg, sd=sd))
    return dict(quality=quality, importance=importance, repeats=PERMUTATION_REPEATS,
                seed=protocol.SEED, params=FOREST_PARAMS)


def diagnostic_tables(report):
    """Report differences in AP and ROC-AUC in the original metric units."""
    if (report["params"] != FOREST_PARAMS or report["seed"] != protocol.SEED
            or report["repeats"] != PERMUTATION_REPEATS):
        raise ValueError("Saved diagnostics differ from the forest configuration")
    quality = pd.DataFrame(report["quality"]).set_index("window")
    quality.insert(6, "gap_ap", quality.train_ap - quality.valid_ap)
    quality["gap_auc"] = quality.train_auc - quality.valid_auc
    imp = pd.DataFrame(report["importance"])
    drops = imp.pivot(index="feature", columns="window", values="drop")
    std = imp.pivot(index="feature", columns="window", values="sd")
    if set(drops.index) != set(protocol.MODEL_FIELDS) or drops.isna().any().any():
        raise ValueError("Incomplete feature importance")
    table = pd.DataFrame({"drop_1": drops[1], "sd_1": std[1],
                          "drop_2": drops[2], "sd_2": std[2]})
    table["mean_drop"] = drops.mean(axis=1)
    return quality, table.sort_values("mean_drop", ascending=False)


def plot_importance(table):
    """Show mean AP decrease for each window in percentage points."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, ax = plt.subplots(figsize=(10.2, 5.3), layout="constrained")
    y = np.arange(len(table))
    for window, offset, color in [(1, -.18, "#c26a35"), (2, .18, "#147773")]:
        ax.barh(y + offset, 100 * table[f"drop_{window}"], height=.33,
                color=color, label=f"Окно {window}")
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8ef")
    ax.axvline(0, color="#627388", lw=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    ax.set_xlabel("Снижение AP после перемешивания, п. п.", labelpad=10)
    ax.set_title("Какие признаки помогают лесу ранжировать клиентов",
                 loc="left", fontsize=14, fontweight="bold", pad=15)
    ax.legend(loc="lower right", frameon=False)
    return fig
