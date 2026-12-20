"""Собирает таблицу «один клиент = одна строка» из clients + purchases.
Все признаки считаются ТОЛЬКО по информации, известной на момент CUTOFF
(последняя транзакция в выгрузке — 2019-03-18 23:40), поэтому утечки из будущего нет.

Запуск: python 01_build_features.py <папка_с_данными>
Результат: <папка_с_данными>/features.parquet
"""
import sys, numpy as np, pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "x5data"
CUTOFF = pd.Timestamp("2019-03-19")      # день после последней транзакции в истории

cl = pd.read_csv(f"{D}/clients.csv.gz", parse_dates=["first_issue_date", "first_redeem_date"])
HDR = ["client_id","transaction_id","transaction_datetime","store_id","purchase_sum",
       "regular_points_received","express_points_received","regular_points_spent","express_points_spent"]
# --- чеки: заголовок чека повторяется на каждой позиции, поэтому берём по одной строке на чек ---
h = pd.read_parquet(f"{D}/purchases.parquet", columns=HDR)
key = ["client_id", "transaction_id"]
trn = h.drop_duplicates(key).reset_index(drop=True)
del h

# --- позиции: агрегаты по чеку и по клиенту, без перевода 45 млн id в строки ---
L = pd.read_parquet(f"{D}/purchases.parquet",
                    columns=["client_id","transaction_id","product_id","product_quantity","trn_sum_from_iss","trn_sum_from_red"])
line = (L.groupby(key, observed=True, sort=False)
          .agg(n_lines=("product_id","size"), sum_iss=("trn_sum_from_iss","sum"), sum_red=("trn_sum_from_red","sum")))
trn = trn.merge(line, left_on=key, right_index=True, how="left", validate="one_to_one")
assert trn.n_lines.sum() == len(L)
for c in ["client_id","transaction_id","store_id"]:
    trn[c] = trn[c].astype(str)
lg = L.groupby("client_id", observed=True)
cl_lines = pd.DataFrame({
    "n_lines_total": lg.size(),
    "n_unique_products": lg["product_id"].nunique(),
    "qty_mean": lg["product_quantity"].mean(),
})
cl_lines["share_zero_qty_lines"] = L.assign(z=(L.product_quantity == 0)).groupby("client_id", observed=True)["z"].mean()
cl_lines.index = cl_lines.index.astype(str)
del L, line
trn["spent_pts"] = trn.regular_points_spent + trn.express_points_spent
trn["recv_pts"] = trn.regular_points_received + trn.express_points_received
trn["has_spend"] = (trn.spent_pts > 0).astype("int8")
trn["hour"] = trn.transaction_datetime.dt.hour
trn["weekend"] = (trn.transaction_datetime.dt.dayofweek >= 5).astype("int8")
trn["night"] = ((trn.hour >= 22) | (trn.hour < 7)).astype("int8")
trn["date"] = trn.transaction_datetime.dt.normalize()
trn["days_ago"] = (CUTOFF - trn["transaction_datetime"]).dt.total_seconds() / 86400
g = trn.groupby("client_id")
f = pd.DataFrame({
    "n_trn": g.size(),
    "n_days_active": g["date"].nunique(),
    "recency_days": g["days_ago"].min(),
    "first_trn_days_ago": g["days_ago"].max(),
    "spend_sum": g["purchase_sum"].sum(),
    "spend_mean": g["purchase_sum"].mean(),
    "spend_median": g["purchase_sum"].median(),
    "spend_max": g["purchase_sum"].max(),
    "spend_std": g["purchase_sum"].std(),
    "lines_mean": g["n_lines"].mean(),
    "points_recv_sum": g["recv_pts"].sum(),
    "points_spent_sum": g["spent_pts"].sum(),
    "share_trn_with_points_spent": g["has_spend"].mean(),
    "express_recv_sum": g["express_points_received"].sum(),
    "redeem_sum": g["sum_red"].sum(),
    "hour_mean": g["hour"].mean(),
    "share_weekend": g["weekend"].mean(),
    "share_night": g["night"].mean(),
    "n_stores": g["store_id"].nunique(),
})
f["redeem_share_of_spend"] = f.redeem_sum / f.spend_sum.replace(0, np.nan)
f["points_spent_share"] = f.points_spent_sum / (f.points_recv_sum + 1)
f["active_span_days"] = f.first_trn_days_ago - f.recency_days
f["avg_gap_days"] = f.active_span_days / (f.n_trn - 1).replace(0, np.nan)
f["trn_per_week"] = f.n_trn / (f.first_trn_days_ago.clip(lower=1) / 7)

# окна «последние N дней» и динамика
for w in (14, 30, 60):
    m = trn[trn.days_ago <= w].groupby("client_id")
    f[f"n_trn_last{w}d"] = m.size()
    f[f"spend_last{w}d"] = m["purchase_sum"].sum()
for c in ["n_trn_last14d","n_trn_last30d","n_trn_last60d","spend_last14d","spend_last30d","spend_last60d"]:
    f[c] = f[c].fillna(0)
prev = trn[(trn.days_ago > 30) & (trn.days_ago <= 60)].groupby("client_id")
f["n_trn_prev30d"] = prev.size(); f["spend_prev30d"] = prev["purchase_sum"].sum()
f[["n_trn_prev30d","spend_prev30d"]] = f[["n_trn_prev30d","spend_prev30d"]].fillna(0)
f["trn_trend_30d"] = (f.n_trn_last30d - f.n_trn_prev30d) / (f.n_trn_prev30d + 1)
f["spend_trend_30d"] = (f.spend_last30d - f.spend_prev30d) / (f.spend_prev30d + 1)

# доля самого частого магазина
top = trn.groupby(["client_id","store_id"], observed=True).size().groupby("client_id").max()
f["top_store_share"] = top / f.n_trn

# ---------- 2. Позиции (товары) ----------
f = f.join(cl_lines)
f["product_repeat_share"] = 1 - f.n_unique_products / f.n_lines_total

# ---------- 3. Клиентские поля ----------
c = cl.set_index("client_id")
out = f.join(c[[]], how="right")           # все 400 162 клиента
out["age_raw"] = c["age"]
bad_age = (c["age"] < 14) | (c["age"] > 100)
out["age"] = c["age"].where(~bad_age)           # нереальный возраст -> пропуск
out["age_is_bad"] = bad_age.astype("int8")
out["gender"] = c["gender"]                     # F / M / U (U = «не указан», это категория, а не пропуск)
out["issue_days_ago"] = (CUTOFF - c["first_issue_date"]).dt.total_seconds() / 86400
fr = c["first_redeem_date"]
# first_redeem_date в выгрузке доходит до 2019-11 — это БУДУЩЕЕ относительно CUTOFF. Утечка!
out["redeemed_by_cutoff"] = (fr < CUTOFF).astype("int8")                    # безопасный признак
out["days_issue_to_redeem"] = (fr.where(fr < CUTOFF) - c["first_issue_date"]).dt.total_seconds() / 86400
out.loc[out.days_issue_to_redeem < 0, "days_issue_to_redeem"] = np.nan      # 536 клиентов: redeem раньше issue
out["LEAK_redeem_na_ever"] = fr.isna().astype("int8")                       # НЕ использовать: знает будущее
out["LEAK_redeem_after_cutoff"] = (fr >= CUTOFF).astype("int8")             # НЕ использовать

# ---------- 4. Цель и воздействие ----------
tr = pd.read_csv(f"{D}/uplift_train.csv.gz").set_index("client_id")
out = out.join(tr, how="left")
out.index.name = "client_id"
out.reset_index().to_parquet(f"{D}/features.parquet", index=False)
print(out.shape); print(out.isna().mean().sort_values(ascending=False).head(10))
