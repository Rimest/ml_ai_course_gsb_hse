"""Рисунки для презентации и отчёта (PNG, светлая тема). Запуск: python 05_figures.py <папка_с_данными> <папка_для_рисунков>"""
import sys, os, numpy as np, pandas as pd, lightgbm as lgb, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = sys.argv[1] if len(sys.argv) > 1 else "x5data"; OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(OUT, exist_ok=True); SEED = 42
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True})
cl = pd.read_csv(f"{D}/clients.csv.gz", parse_dates=["first_issue_date", "first_redeem_date"])
f = pd.read_parquet(f"{D}/features.parquet").merge(pd.read_csv(f"{D}/split.csv"), on="client_id")

# 1. first_redeem_date по месяцам относительно даты отсечения
m = cl.first_redeem_date.dt.to_period("M").value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 4))
cols = [BLUE if pd.Period(k) <= pd.Period("2019-03") else ORANGE for k in m.index.astype(str)]
ax.bar(m.index.astype(str), m.values / 1000, color=cols, width=.7)
ax.set_ylabel("клиентов, тыс."); ax.tick_params(axis="x", rotation=60); ax.grid(axis="x", visible=False)
ax.set_title("Первое погашение баллов: после 18.03.2019 — это будущее", loc="left", color=INK, fontsize=12)
ax.text(.99, .80, "синий — известно\nна момент рассылки\nоранжевый — из будущего\n(11% клиентов)", transform=ax.transAxes,
        ha="right", va="top", color=INK, fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_first_redeem_leak.png", dpi=200); plt.close()

# 2. отклик по группам с 95% ДИ
t, c = f[f.treatment_flg == 1].target, f[f.treatment_flg == 0].target
se = lambda s: 1.96 * np.sqrt(s.mean() * (1 - s.mean()) / len(s))
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.bar(["контроль\n(без SMS)", "воздействие\n(с SMS)"], [c.mean() * 100, t.mean() * 100], yerr=[se(c) * 100, se(t) * 100],
       color=[ORANGE, BLUE], width=.5, capsize=4, ecolor=MUTED)
for i, s in enumerate([c, t]): ax.text(i, s.mean() * 100 / 2, f"{s.mean()*100:.1f}%", ha="center", color="white", fontsize=13, fontweight="bold")
ax.set_ylim(0, 75); ax.set_ylabel("доля купивших, %"); ax.grid(axis="x", visible=False)
ate = t.mean() - c.mean(); ax.set_title(f"Средний эффект рассылки: +{ate*100:.1f} п.п. (n={len(f.dropna(subset=['target'])):,})".replace(",", " "), loc="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_response_by_group.png", dpi=200); plt.close()

# 3. разброс метрики uplift@30%: 5-fold CV по train+valid (тест не используется)
from sklearn.model_selection import StratifiedKFold
f = pd.read_parquet(f"{D}/features_v2.parquet").merge(pd.read_csv(f"{D}/split.csv"), on="client_id")
f = f[f.part != "test"].reset_index(drop=True); f["gender"] = f.gender.astype("category")
base = list(pd.read_parquet(f"{D}/features.parquet").columns)
LEAK = ["LEAK_redeem_na_ever", "LEAK_redeem_after_cutoff"]; ID = ["client_id", "treatment_flg", "target", "part"]
safe = [x for x in base if x not in ID + LEAK and x != "age_raw"]
newf = [x for x in f.columns if x not in base + ["part"]]
P = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=.8, subsample_freq=1,
         colsample_bytree=.8, random_state=SEED, verbose=-1)
y, tt = f.target.values.astype(int), f.treatment_flg.values.astype(int)
def oof(cols):
    s = np.zeros(len(f))
    for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=SEED).split(f, tt * 2 + y):
        d = f.iloc[a_]
        m1 = lgb.LGBMClassifier(**P).fit(d.loc[d.treatment_flg == 1, cols], d.loc[d.treatment_flg == 1, "target"])
        m0 = lgb.LGBMClassifier(**P).fit(d.loc[d.treatment_flg == 0, cols], d.loc[d.treatment_flg == 0, "target"])
        s[b_] = m1.predict_proba(f.iloc[b_][cols])[:, 1] - m0.predict_proba(f.iloc[b_][cols])[:, 1]
    return s
def uplift_score(pred, t, y, rate=0.3):
    """Официальный Uplift Score соревнования (uplift_solution.py): топ-30% отдельно в treatment и в контроле."""
    o = np.argsort(-pred)
    tn = int((t == 1).sum() * rate); cn = int((t == 0).sum() * rate)
    return y[o][t[o] == 1][:tn].mean() - y[o][t[o] == 0][:cn].mean()
def u30(i, s):
    return uplift_score(s[i], tt[i], y[i])
sc = {"случайный отбор": np.random.default_rng(SEED).random(len(f)), "правило: мало чеков": -f.n_trn.values.astype(float),
      "T-learner (LightGBM)": oof(safe), "T-learner + товары": oof(safe + newf), "T-learner + утечка": oof(safe + LEAK)}
rng = np.random.default_rng(SEED); ix = [rng.integers(0, len(f), len(f)) for _ in range(300)]; allix = np.arange(len(f))
fig, ax = plt.subplots(figsize=(7.5, 4.2)); boot = {}
for k, (name, s) in enumerate(sc.items()):
    b = np.array([u30(i, s) for i in ix]) * 100; boot[name] = b; v = u30(allix, s) * 100
    print(f"{name:24s} {v:.2f} [{np.percentile(b,2.5):.2f}; {np.percentile(b,97.5):.2f}]")
    ax.plot([np.percentile(b, 2.5), np.percentile(b, 97.5)], [k, k], color=MUTED, lw=2, solid_capstyle="round")
    ax.plot(v, k, "o", color=BLUE if "T-learner" in name else ORANGE if "правило" in name else MUTED, ms=9, mec="white", mew=2)
    ax.text(np.percentile(b, 97.5) + .1, k, f"{v:.1f} п.п.", va="center", color=INK, fontsize=10)
for a_, b_ in [("T-learner + товары", "T-learner (LightGBM)"), ("T-learner + утечка", "T-learner (LightGBM)"), ("T-learner (LightGBM)", "правило: мало чеков")]:
    d = boot[a_] - boot[b_]; print(f"разность {a_} − {b_}: {d.mean():+.2f} [{np.percentile(d,2.5):+.2f}; {np.percentile(d,97.5):+.2f}] п.п.")
ax.set_yticks(range(len(sc))); ax.set_yticklabels(sc.keys(), color=INK); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
n_txt = f"{len(f):,}".replace(",", " ")
ax.set_xlabel(f"uplift@30%, п.п.\nточка — оценка, линия — 95% бутстрэп-интервал (5-fold CV, n={n_txt})")
ax.set_title("Эффект SMS среди 30% клиентов\nс наибольшим прогнозом", loc="left", color=INK, fontsize=11.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_uplift_at_30_noise.png", dpi=200); plt.close()
print("ok")
