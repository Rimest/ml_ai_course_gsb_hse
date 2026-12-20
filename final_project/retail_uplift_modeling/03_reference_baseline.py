"""Референс для команды моделей: сколько даёт простая T-learner модель на валидации
и насколько завышает результат утечка first_redeem_date. Тест НЕ используется.
Запуск: python 03_reference_baseline.py <папка_с_данными>
"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
D = sys.argv[1] if len(sys.argv) > 1 else "x5data"
SEED = 42
f = pd.read_parquet(f"{D}/features.parquet").merge(pd.read_csv(f"{D}/split.csv"), on="client_id")
f["gender"] = f["gender"].astype("category")
LEAK = ["LEAK_redeem_na_ever", "LEAK_redeem_after_cutoff"]
ID = ["client_id", "treatment_flg", "target", "part"]
safe = [c for c in f.columns if c not in ID + LEAK and c != "age_raw"]
tr, va = f[f.part == "train"], f[f.part == "valid"]

def uplift_score(pred, t, y, rate=0.3):
    """Официальный Uplift Score соревнования (uplift_solution.py): топ-30% отдельно в treatment и в контроле."""
    o = np.argsort(-pred)
    tn = int((t == 1).sum() * rate); cn = int((t == 0).sum() * rate)
    return y[o][t[o] == 1][:tn].mean() - y[o][t[o] == 0][:cn].mean()
def uplift_at_k(y, t, score, k=0.30):
    return uplift_score(score, t, y, k)

def qini_auuc(y, t, score):
    """Qini-коэффициент и AUUC (нормировка — как в scikit-uplift: площадь между кривой и случайной линией)."""
    o = np.argsort(-score); y, t = y[o], t[o]
    n = len(y); nt = np.cumsum(t); nc = np.cumsum(1 - t)
    yt = np.cumsum(y * t); yc = np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        qini = yt - yc * np.where(nc > 0, nt / nc, 0)               # накопленный прирост в «штуках»
    x = np.arange(1, n + 1)
    rand = qini[-1] * x / n
    q_coef = (qini - rand).sum() / n / abs(qini[-1]) if qini[-1] else np.nan   # относительная площадь над случайной
    return q_coef, qini.sum() / n

def fit_predict(cols, params=None):
    p = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    if params: p.update(params)
    m1 = lgb.LGBMClassifier(**p).fit(tr.loc[tr.treatment_flg == 1, cols], tr.loc[tr.treatment_flg == 1, "target"])
    m0 = lgb.LGBMClassifier(**p).fit(tr.loc[tr.treatment_flg == 0, cols], tr.loc[tr.treatment_flg == 0, "target"])
    return m1.predict_proba(va[cols])[:, 1] - m0.predict_proba(va[cols])[:, 1], m1

y, t = va.target.values, va.treatment_flg.values
print(f"valid n={len(va)}  ATE на валидации = {y[t==1].mean()-y[t==0].mean():.4f}  (случайный отбор 30% даёт то же)")
rng = np.random.default_rng(SEED)
res = {}
res["случайный отбор"] = uplift_at_k(y, t, rng.random(len(y)))
res["простое правило: давно не покупали (recency)"] = uplift_at_k(y, t, va.recency_days.values)
res["простое правило: мало чеков"] = uplift_at_k(y, t, -va.n_trn.values)
for name, cols in {"T-learner, безопасные признаки": safe,
                   "T-learner, + утечка first_redeem": safe + LEAK}.items():
    s, m = fit_predict(cols)
    res[name] = uplift_at_k(y, t, s)
    q, a = qini_auuc(y, t, s)
    print(f"{name:45s} uplift@30% = {res[name]:.4f}   Qini(rel)={q:.3f}")
    if "безопасные" in name:
        imp = pd.Series(m.booster_.feature_importance("gain"), cols).sort_values(ascending=False)
        print("  топ-10 признаков модели 'treated' по gain:", (imp / imp.sum()).head(10).round(3).to_dict())
print("\nuplift@30% на валидации:")
for k, v in res.items(): print(f"  {k:48s} {v:+.4f}")
