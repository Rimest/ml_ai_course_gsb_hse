"""Пример решения организаторов (uplift_solution.py): GradientBoosting T-learner только на полях clients.csv,
пропуски = 0 (включая first_redeem_date — то есть с утечкой!). Оцениваем на НАШЕМ разбиении (train -> valid) официальной метрикой."""
import sys, numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
D = sys.argv[1] if len(sys.argv) > 1 else "x5data"
def uplift_fit_predict(model, X, t, y, Xt):
    m1 = clone(model).fit(X[t == 1], y[t == 1]); m0 = clone(model).fit(X[t == 0], y[t == 0])
    return m1.predict_proba(Xt)[:, 1] - m0.predict_proba(Xt)[:, 1]
def uplift_score(pred, t, y, rate=0.3):
    o = np.argsort(-pred); tn = int((t == 1).sum() * rate); cn = int((t == 0).sum() * rate)
    return y[o][t[o] == 1][:tn].mean() - y[o][t[o] == 0][:cn].mean()
cl = pd.read_csv(f"{D}/clients.csv.gz").set_index("client_id")
iss = pd.to_datetime(cl.first_issue_date).astype("int64") / 1e9; red = pd.to_datetime(cl.first_redeem_date).astype("int64") / 1e9
red = red.where(cl.first_redeem_date.notna())
X = pd.DataFrame({"gM": (cl.gender == "M") * 1, "gF": (cl.gender == "F") * 1, "gU": (cl.gender == "U") * 1, "age": cl.age,
                  "issue": iss, "redeem": red, "delay": red - iss}).fillna(0)
tr = pd.read_csv(f"{D}/uplift_train.csv.gz").set_index("client_id").join(pd.read_csv(f"{D}/split.csv").set_index("client_id"))
a, v = tr[tr.part == "train"], tr[tr.part == "valid"]
pred = uplift_fit_predict(GradientBoostingClassifier(random_state=42), X.loc[a.index].values, a.treatment_flg.values, a.target.values, X.loc[v.index].values)
print("Официальный baseline организаторов (только clients.csv, с first_redeem), uplift@30% на нашей valid:",
      round(uplift_score(pred, v.treatment_flg.values, v.target.values), 4))

# ---- то же на 5-fold CV по train+valid, парный бутстрэп против нашей модели на всех безопасных признаках ----
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
f = pd.read_parquet(f"{D}/features_v2.parquet").merge(pd.read_csv(f"{D}/split.csv"), on="client_id")
f = f[f.part != "test"].reset_index(drop=True); f["gender"] = f.gender.astype("category")
y, t = f.target.values.astype(int), f.treatment_flg.values.astype(int)
Xo = X.loc[f.client_id].values                                   # признаки организаторов (с first_redeem)
safe = [c for c in pd.read_parquet(f"{D}/features.parquet").columns
        if c not in ["client_id", "treatment_flg", "target", "age_raw"] and not c.startswith("LEAK")]
P = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=.8, subsample_freq=1,
         colsample_bytree=.8, random_state=42, verbose=-1)
oof_off = np.zeros(len(f)); oof_my = np.zeros(len(f))
for tr_, va_ in StratifiedKFold(5, shuffle=True, random_state=42).split(f, t * 2 + y):
    oof_off[va_] = uplift_fit_predict(GradientBoostingClassifier(random_state=42), Xo[tr_], t[tr_], y[tr_], Xo[va_])
    d = f.iloc[tr_]
    m1 = lgb.LGBMClassifier(**P).fit(d.loc[d.treatment_flg == 1, safe], d.loc[d.treatment_flg == 1, "target"])
    m0 = lgb.LGBMClassifier(**P).fit(d.loc[d.treatment_flg == 0, safe], d.loc[d.treatment_flg == 0, "target"])
    oof_my[va_] = m1.predict_proba(f.iloc[va_][safe])[:, 1] - m0.predict_proba(f.iloc[va_][safe])[:, 1]
rng = np.random.default_rng(42); idx = [rng.integers(0, len(f), len(f)) for _ in range(300)]
sc = lambda s, i: uplift_score(s[i], t[i], y[i])
b_off = np.array([sc(oof_off, i) for i in idx]); b_my = np.array([sc(oof_my, i) for i in idx]); all_ = np.arange(len(f))
print(f"CV n={len(f)}: baseline организаторов {sc(oof_off, all_):+.4f} [{np.percentile(b_off,2.5):+.4f}; {np.percentile(b_off,97.5):+.4f}]")
print(f"CV n={len(f)}: наша модель, {len(safe)} безопасных признаков {sc(oof_my, all_):+.4f} [{np.percentile(b_my,2.5):+.4f}; {np.percentile(b_my,97.5):+.4f}]")
d = b_my - b_off; print(f"разность (наша − организаторов): {d.mean():+.4f} [{np.percentile(d,2.5):+.4f}; {np.percentile(d,97.5):+.4f}]")
