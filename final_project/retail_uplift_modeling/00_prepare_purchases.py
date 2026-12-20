"""Читает purchases.csv.gz порциями и сохраняет компактный parquet (типы уменьшены).
Запуск: python 00_prepare_purchases.py <папка_с_данными>
"""
import sys, pandas as pd, numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else "x5data"
parts = []
for ch in pd.read_csv(f"{d}/purchases.csv.gz", chunksize=5_000_000, parse_dates=["transaction_datetime"]):
    for c in ["regular_points_received","express_points_received","regular_points_spent",
              "express_points_spent","purchase_sum","product_quantity","trn_sum_from_iss","trn_sum_from_red"]:
        ch[c] = ch[c].astype("float32")
    parts.append(ch)
p = pd.concat(parts, ignore_index=True)
for c in ["client_id","transaction_id","store_id","product_id"]:
    p[c] = p[c].astype("category")
p.to_parquet(f"{d}/purchases.parquet", index=False)
print(p.shape)
