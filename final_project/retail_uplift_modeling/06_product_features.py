"""Признаки по справочнику товаров (products.csv). Дополняет features.parquet -> features_v2.parquet.
Все признаки — по истории до CUTOFF, утечки нет. Запуск: python 06_product_features.py <папка_с_данными> <products.csv>
"""
import sys, numpy as np, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else "x5data"
PR = sys.argv[2] if len(sys.argv) > 2 else f"{D}/products.csv"
K = 12                                                 # число крупнейших категорий level_2, остальное — "прочие"
prod = pd.read_csv(PR).set_index("product_id")
L = pd.read_parquet(f"{D}/purchases.parquet", columns=["client_id", "product_id", "trn_sum_from_iss", "product_quantity"])
cc = L.client_id.cat; pc = L.product_id.cat
n_cl = len(cc.categories); ci = cc.codes.astype(np.int64).values
pcode = pc.codes.astype(np.int64).values
pa = prod.reindex(pc.categories)                        # атрибуты товара для каждой категории product_id
known = pa["level_2"].notna().values
money = L.trn_sum_from_iss.values.astype(np.float64)
del L
def per_client(w, mask=None):
    m = np.ones(len(ci), bool) if mask is None else mask
    return np.bincount(ci[m], weights=w[m] if w is not None else None, minlength=n_cl)
lines = per_client(None); spend = per_client(money)
f = pd.DataFrame(index=pd.Index(cc.categories.astype(str), name="client_id"))
kn = known[pcode]                                       # строка известна в справочнике
f["prod_known_share"] = per_client(None, kn) / lines
# СТМ и алкоголь (доли по позициям и по деньгам)
for col, nm in [("is_own_trademark", "own_tm"), ("is_alcohol", "alcohol")]:
    flag = pa[col].fillna(0).values.astype(bool)[pcode]
    f[f"{nm}_share_lines"] = per_client(None, flag) / lines
    f[f"{nm}_share_spend"] = per_client(money, flag) / np.where(spend > 0, spend, np.nan)
# доли трат по level_1 и по крупнейшим level_2
for lvl, top in [("level_1", None), ("level_2", K)]:
    codes = pa[lvl].astype("category")
    cat_codes = codes.cat.codes.values                  # -1 = неизвестно
    if top:
        vol = pd.Series(np.bincount(pcode, weights=money, minlength=len(pa)))
        by = vol.groupby(cat_codes).sum().drop(-1, errors="ignore").sort_values(ascending=False)
        keep = list(by.index[:top])
    else:
        keep = list(range(len(codes.cat.categories)))
    for j, c in enumerate(keep):
        mask = (cat_codes[pcode] == c)
        f[f"{lvl}_top{j+1}_spend_share"] = per_client(money, mask) / np.where(spend > 0, spend, np.nan)
# разнообразие: число уникальных level_2/level_3/брендов/производителей
for col in ["level_2", "level_3", "brand_id", "vendor_id"]:
    cat_codes = pa[col].astype("category").cat.codes.values[pcode].astype(np.int64)
    ok = cat_codes >= 0
    key = np.unique(ci[ok] * (cat_codes.max() + 1) + cat_codes[ok])
    f[f"n_unique_{col}"] = np.bincount(key // (cat_codes.max() + 1), minlength=n_cl)
f["brand_known_share"] = per_client(None, pa["brand_id"].notna().values[pcode]) / lines
net = pa["netto"].values[pcode]; okn = ~np.isnan(net)
f["netto_mean"] = per_client(np.nan_to_num(net), okn) / np.where(per_client(None, okn) > 0, per_client(None, okn), np.nan)
# итог
base = pd.read_parquet(f"{D}/features.parquet").set_index("client_id")
out = base.join(f, how="left")
out.reset_index().to_parquet(f"{D}/features_v2.parquet", index=False)
print(out.shape, "новых признаков:", f.shape[1]); print(f.describe().T[["mean", "min", "max"]].round(3))
