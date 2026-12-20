"""Проверки качества purchases (дубли, структура чека, выбросы) -> purchase_checks.json.
Запуск: python 00b_purchase_checks.py <папка_с_данными>  (нужен purchases.parquet из 00_prepare_purchases.py)
Считается по этапам и только по нужным столбцам, чтобы не упираться в память."""
import sys, json, gc, numpy as np, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else "x5data"; F = f"{D}/purchases.parquet"
out = {}
key = ["client_id", "transaction_id"]
out["receipt_key"] = key
# этап 1: суммы и количество
a = pd.read_parquet(F, columns=key + ["purchase_sum", "product_quantity", "trn_sum_from_red"])
trn = a.drop_duplicates(key)                       # сумма повторяется на каждой позиции чека
out["rows"] = int(len(a)); out["transactions"] = int(len(trn))
out["transaction_ids"] = int(trn.transaction_id.nunique())
out["lines_per_transaction"] = out["rows"] / out["transactions"]
out["naive_over_true_sum"] = float(a.purchase_sum.sum() / trn.purchase_sum.sum())
out["zero_quantity_lines"] = int((a.product_quantity == 0).sum()); out["negative_quantity_lines"] = int((a.product_quantity < 0).sum())
out["trn_sum_from_red_missing_share"] = float(a.trn_sum_from_red.isna().mean())
ps = trn.purchase_sum
out.update(check_median=float(ps.median()), check_mean=float(ps.mean()), check_q999=float(ps.quantile(.999)),
           check_max=float(ps.max()), zero_checks=int((ps == 0).sum()))
del a, trn, ps; gc.collect()
# этап 2: заголовок чека должен быть одинаков на всех позициях
h = pd.read_parquet(F, columns=key + ["store_id", "transaction_datetime", "purchase_sum"]).drop_duplicates()
out["transactions_with_inconsistent_header"] = int(len(h[h.duplicated(key)].drop_duplicates(key)))
assert out["transactions_with_inconsistent_header"] == 0
shared = h[h.transaction_id.duplicated(keep=False)].copy()
shared["day"] = shared.transaction_datetime.dt.date
counts = shared.groupby("transaction_id", observed=True)[["client_id", "store_id", "day", "purchase_sum"]].nunique()
out["shared_transaction_ids"] = int(len(counts))
out["different_headers"] = int(counts.eq(2).all(axis=1).sum())
out["clients"] = int(h.client_id.nunique()); out["stores"] = int(h.store_id.nunique())
out["date_min"] = str(h.transaction_datetime.min()); out["date_max"] = str(h.transaction_datetime.max())
pc = h.groupby("client_id", observed=True).size()
out.update(trn_per_client_median=float(pc.median()), trn_per_client_min=int(pc.min()), trn_per_client_max=int(pc.max()))
del h, pc; gc.collect()
# этап 3: точные дубли позиций и число товаров
b = pd.read_parquet(F, columns=key + ["product_id", "product_quantity", "trn_sum_from_iss"])
out["products"] = int(b.product_id.nunique()); out["exact_duplicate_lines"] = int(b.duplicated().sum())
json.dump(out, open(f"{D}/purchase_checks.json", "w"), ensure_ascii=False, indent=1); print(out)
