"""(а) Разброс uplift@30% (бутстрэп по валидации) и сравнение с утечкой,
(б) сценарная экономика: порог безубыточности и прибыль на клиента.
Запуск: python 04_noise_and_economics.py <папка_с_данными>
"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
D = sys.argv[1] if len(sys.argv) > 1 else "x5data"; SEED = 42
f = pd.read_parquet(f"{D}/features.parquet").merge(pd.read_csv(f"{D}/split.csv"), on="client_id")
f["gender"] = f.gender.astype("category")
LEAK = ["LEAK_redeem_na_ever", "LEAK_redeem_after_cutoff"]; ID = ["client_id","treatment_flg","target","part"]
safe = [c for c in f.columns if c not in ID + LEAK and c != "age_raw"]
tr, va = f[f.part == "train"], f[f.part == "valid"]
P = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8,
         subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)

# (0) утечка в обычной (response) задаче: насколько first_redeem_date «угадывает» покупку
for name, cols in {"response-модель, безопасные": safe, "response-модель, + утечка": safe + LEAK}.items():
    m = lgb.LGBMClassifier(**P).fit(tr[cols], tr.target)
    print(f"{name:35s} AUC(target) на valid = {roc_auc_score(va.target, m.predict_proba(va[cols])[:,1]):.4f}")
print("доля покупателей: redeem_na_ever=1 ->", f.loc[f.LEAK_redeem_na_ever==1,"target"].mean().round(3),
      "| redeemed_by_cutoff=1 ->", f.loc[f.redeemed_by_cutoff==1,"target"].mean().round(3),
      "| redeem после cutoff ->", f.loc[f.LEAK_redeem_after_cutoff==1,"target"].mean().round(3))

# (1) разброс метрики
def tlearner(cols):
    m1 = lgb.LGBMClassifier(**P).fit(tr.loc[tr.treatment_flg==1, cols], tr.loc[tr.treatment_flg==1, "target"])
    m0 = lgb.LGBMClassifier(**P).fit(tr.loc[tr.treatment_flg==0, cols], tr.loc[tr.treatment_flg==0, "target"])
    return m1.predict_proba(va[cols])[:,1] - m0.predict_proba(va[cols])[:,1]
def uplift_score(pred, t, y, rate=0.3):
    """Официальный Uplift Score соревнования (uplift_solution.py): топ-30% отдельно в treatment и в контроле."""
    o = np.argsort(-pred)
    tn = int((t == 1).sum() * rate); cn = int((t == 0).sum() * rate)
    return y[o][t[o] == 1][:tn].mean() - y[o][t[o] == 0][:cn].mean()
def u30(y, t, s, k=.3):
    return uplift_score(s, t, y, k)
y, t = va.target.values, va.treatment_flg.values
scores = {"случайный": np.random.default_rng(SEED).random(len(y)), "мало чеков": -va.n_trn.values,
          "T-learner safe": tlearner(safe), "T-learner +leak": tlearner(safe + LEAK)}
rng = np.random.default_rng(SEED); B = 300; idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
print("\nuplift@30% на валидации, 95% бутстрэп-интервал:")
boot = {}
for k, s in scores.items():
    b = np.array([u30(y[i], t[i], s[i]) for i in idx]); boot[k] = b
    print(f"  {k:18s} {u30(y,t,s):+.4f}  [{np.percentile(b,2.5):+.4f}; {np.percentile(b,97.5):+.4f}]")
d = boot["T-learner safe"] - boot["мало чеков"]
print(f"  разность T-learner − правило 'мало чеков': {d.mean():+.4f}  [{np.percentile(d,2.5):+.4f}; {np.percentile(d,97.5):+.4f}]")
d = boot["T-learner safe"] - boot["T-learner +leak"]
print(f"  разность safe − leak: {d.mean():+.4f}  [{np.percentile(d,2.5):+.4f}; {np.percentile(d,97.5):+.4f}]")

# (2) экономика: сценарные допущения (в данных нет ни маржи, ни цены SMS)
trn_mean = f.spend_mean.mean(); print(f"\nсредний чек (среднее по клиентам средних чеков) = {trn_mean:.0f} руб")
ate = y[t==1].mean() - y[t==0].mean(); top30 = u30(y, t, scores['T-learner safe'])
print("прибыль на ОДНОГО клиента сегмента, руб = uplift*M - C   (M = чек*маржа)")
print("маржа  SMS,руб | порог uplift=C/M | массовая рассылка (ATE=%.3f) | топ-30%% модели (uplift=%.3f)" % (ate, top30))
for mg in (0.15, 0.25, 0.35):
    for c in (1, 3, 5):
        M = trn_mean * mg
        print(f"{mg:4.0%}   {c:4d}     | {c/M:6.3f}           | {ate*M-c:+8.2f}                   | {top30*M-c:+8.2f}")
