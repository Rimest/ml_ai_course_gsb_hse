"""Дают ли признаки по товарам прирост? 5-fold CV по train+valid (тест не используется), T-learner LightGBM,
парный бутстрэп разности uplift@30%. Запуск: python 07_eval_product_features.py <папка_с_данными>"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
D = sys.argv[1] if len(sys.argv) > 1 else "x5data"; SEED = 42
f = pd.read_parquet(f"{D}/features_v2.parquet").merge(pd.read_csv(f"{D}/split.csv"), on="client_id")
f = f[f.part != "test"].reset_index(drop=True); f["gender"] = f.gender.astype("category")
base = pd.read_parquet(f"{D}/features.parquet").columns
ID = ["client_id", "treatment_flg", "target", "part"]
safe = [c for c in base if c not in ID and not c.startswith("LEAK") and c != "age_raw"]
newf = [c for c in f.columns if c not in list(base) + ["part"]]
P = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=.8,
         subsample_freq=1, colsample_bytree=.8, random_state=SEED, verbose=-1)
y, t = f.target.values.astype(int), f.treatment_flg.values.astype(int)
def oof(cols):
    s = np.zeros(len(f))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(f, t * 2 + y):
        d = f.iloc[tr]
        m1 = lgb.LGBMClassifier(**P).fit(d.loc[d.treatment_flg == 1, cols], d.loc[d.treatment_flg == 1, "target"])
        m0 = lgb.LGBMClassifier(**P).fit(d.loc[d.treatment_flg == 0, cols], d.loc[d.treatment_flg == 0, "target"])
        s[va] = m1.predict_proba(f.iloc[va][cols])[:, 1] - m0.predict_proba(f.iloc[va][cols])[:, 1]
    return s
def uplift_score(pred, t, y, rate=0.3):
    """Официальный Uplift Score соревнования (uplift_solution.py): топ-30% отдельно в treatment и в контроле."""
    o = np.argsort(-pred)
    tn = int((t == 1).sum() * rate); cn = int((t == 0).sum() * rate)
    return y[o][t[o] == 1][:tn].mean() - y[o][t[o] == 0][:cn].mean()
def u30(i, s):
    return uplift_score(s[i], t[i], y[i])
sc = {"безопасные": oof(safe), "безопасные + товары": oof(safe + newf),
      "правило: мало чеков": -f.n_trn.values.astype(float), "случайный": np.random.default_rng(SEED).random(len(f))}
rng = np.random.default_rng(SEED); idx = [rng.integers(0, len(f), len(f)) for _ in range(300)]
allix = np.arange(len(f)); boot = {}
print(f"n={len(f)}; uplift@30% по out-of-fold прогнозам, 95% бутстрэп-интервал:")
for k, s in sc.items():
    b = np.array([u30(i, s) for i in idx]); boot[k] = b
    print(f"  {k:22s} {u30(allix, s):+.4f} [{np.percentile(b,2.5):+.4f}; {np.percentile(b,97.5):+.4f}]")
for a, b_ in [("безопасные + товары", "безопасные"), ("безопасные + товары", "правило: мало чеков"), ("безопасные", "правило: мало чеков")]:
    d = boot[a] - boot[b_]; print(f"  разность «{a}» − «{b_}»: {d.mean():+.4f} [{np.percentile(d,2.5):+.4f}; {np.percentile(d,97.5):+.4f}]")
# важность новых признаков (на всех данных train+valid, модель treated)
m = lgb.LGBMClassifier(**P).fit(f.loc[f.treatment_flg == 1, safe + newf], f.loc[f.treatment_flg == 1, "target"])
imp = pd.Series(m.booster_.feature_importance("gain"), safe + newf); imp /= imp.sum()
print("доля gain у новых признаков (response, treated):", round(imp[newf].sum(), 3))
print(imp[newf].sort_values(ascending=False).head(6).round(4).to_dict())
