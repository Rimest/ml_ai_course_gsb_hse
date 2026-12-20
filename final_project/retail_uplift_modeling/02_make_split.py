"""Фиксированное разбиение размеченных клиентов: train 60% / valid 20% / test 20%.
Стратификация по (treatment_flg, target), чтобы в каждой части одинаковые доли групп и откликов.
Тест откладывается один раз и не трогается до финальной оценки.
Запуск: python 02_make_split.py <папка_с_данными>   ->  <папка>/split.csv (client_id, part)
"""
import sys, pandas as pd
from sklearn.model_selection import train_test_split
D = sys.argv[1] if len(sys.argv) > 1 else "x5data"
SEED = 42
tr = pd.read_csv(f"{D}/uplift_train.csv.gz")
strat = tr.treatment_flg.astype(str) + "_" + tr.target.astype(str)
trv, te = train_test_split(tr.client_id, test_size=0.20, random_state=SEED, stratify=strat)
strat2 = strat.loc[trv.index]
trn, va = train_test_split(trv, test_size=0.25, random_state=SEED, stratify=strat2)   # 0.25*0.8 = 0.2
out = pd.concat([pd.DataFrame({"client_id": trn, "part": "train"}),
                 pd.DataFrame({"client_id": va, "part": "valid"}),
                 pd.DataFrame({"client_id": te, "part": "test"})])
out.to_csv(f"{D}/split.csv", index=False)
print(out.part.value_counts())
