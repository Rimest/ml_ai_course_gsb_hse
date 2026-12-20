"""Диагностика утечки целевой переменной через f1-f5 по сырым лентам. Только агрегаты.
Выборки: train-дни 6-12 и 17-19 из блоков order[4:36] (без пилота и аудита) и вся val.
auc_within_feed - AUC признака внутри ленты; auc_within_item - внутри одного объявления среди его показов;
item_var_share - доля дисперсии признака между объявлениями.
Запуск: python leak_diag_f15.py [файл.csv]; по умолчанию leak_diag_f15.csv."""
import zipfile, io, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
from wide import order, audit, root

Z = zipfile.ZipFile(os.environ.get('AVITO_ARCHIVE', root / 'competition.zip'))
F = ['f1', 'f2', 'f3', 'f4', 'f5']

def load(names):
    out = []
    for p in names:
        raw = pq.read_table(io.BytesIO(Z.read(p)))
        L = ['item_id', 'target'] + (['pos'] if 'pos' in raw.column_names else []) + F
        t = raw.select(['feed_id', 'timestamp', 'user_id'] + L).combine_chunks()
        n = t['target'].chunk(0).value_lengths().to_numpy()
        d = {k: np.repeat(t[k].chunk(0).to_numpy(), n) for k in ['feed_id', 'timestamp', 'user_id']}
        for k in L:
            d[k] = t[k].chunk(0).flatten().to_numpy()
        out.append(pd.DataFrame(d))
    df = pd.concat(out, ignore_index=True)
    df['day'] = pd.to_datetime(df.timestamp, unit='s', utc=True).dt.tz_convert('Europe/Moscow').dt.day.astype('int8')
    return df

def feed_auc(df, col, key='feed_id'):
    r = df.groupby(key)[col].rank(method='average')
    g = pd.DataFrame({'k': df[key].values, 'y': df.target.values, 'r': r.values})
    s = g.groupby('k').agg(P=('y', 'sum'), n=('y', 'size'), R=('r', lambda v: 0))
    s['R'] = g[g.y == 1].groupby('k').r.sum()
    s = s[(s.P > 0) & (s.P < s.n)]
    N = s.n - s.P
    auc = (s.R - s.P * (s.P + 1) / 2) / (s.P * N)
    return float(np.average(auc, weights=s.P * N)), len(s)

def run(df, label):
    rows = []
    # предметы, у которых есть и положительные, и отрицательные показы
    st = df.groupby('item_id').target.agg(['sum', 'size'])
    both = st[(st['sum'] > 0) & (st['sum'] < st['size'])].index
    w = df[df.item_id.isin(both)].copy()
    for f in F:
        sd = df[f].std()
        across = (df.loc[df.target == 1, f].mean() - df.loc[df.target == 0, f].mean()) / sd
        auc_feed, nf = feed_auc(df, f)
        w['dm'] = w[f] - w.groupby('item_id')[f].transform('mean')
        within = (w.loc[w.target == 1, 'dm'].mean() - w.loc[w.target == 0, 'dm'].mean()) / sd
        auc_item, ni = feed_auc(w, f, key='item_id')
        # доля дисперсии f, объяснённая предметом
        var_item = 1 - (w[f] - w.groupby('item_id')[f].transform('mean')).var() / w[f].var()
        rho_pos = df[[f, 'pos']].corr(method='spearman').iloc[0, 1] if 'pos' in df else np.nan
        rows.append(dict(sample=label, feature=f, rows=len(df), feeds=nf, items_both=ni,
                         auc_within_feed=round(float(auc_feed), 4), auc_within_item=round(float(auc_item), 4),
                         diff_across_sd=round(float(across), 3), diff_within_item_sd=round(float(within), 3),
                         item_var_share=round(float(var_item), 3), spearman_pos=round(float(rho_pos), 3)))
        print(rows[-1], flush=True)
    return rows

if __name__ == '__main__':
    tr = sorted(n for n in Z.namelist() if n.startswith('competition/train/impressions/part-'))
    va = sorted(n for n in Z.namelist() if n.startswith('competition/val/impressions/part-'))
    rows = []
    d = load([tr[i] for i in order[4:36]])
    assert not set(order[4:36]) & set(audit)
    rows += run(d[d.day.between(6, 12)], 'train 6-12, 32 блока')
    rows += run(d[d.day.between(17, 19)], 'train 17-19, 32 блока')
    del d
    rows += run(load(va), 'val 22-25')
    pd.DataFrame(rows).to_csv(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'leak_diag_f15.csv'), index=False)
