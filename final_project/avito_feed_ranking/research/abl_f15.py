"""Переобучение без f1-f5 по протоколу ablate.py (QueryRMSE, depth 7, lr 0.09, 120 деревьев, l2 4) на CPU.
Обучение: train-дни 16 первых блоков order; оценка: pilot dev (17-19 сентября). Только агрегаты.
CPU-числа сравниваются между собой, а не с GPU-таблицами abl_*.csv.
Запуск: python abl_f15.py [файл.csv] [сиды...]; по умолчанию abl_f15_cpu.csv и сиды 42 7 123."""
import sys, time
from wide_grid import *
from features import basic
from catboost import CatBoostRanker

def fit(t, cols, seed):
    opt = dict(task_type='CPU', thread_count=4, iterations=120, depth=7, learning_rate=.09, random_seed=seed,
               allow_writing_files=False, verbose=False, loss_function='QueryRMSE', l2_leaf_reg=4,
               one_hot_max_size=60, border_count=64, cat_features=['category_id'] if 'category_id' in cols else None)
    s = time.monotonic()
    m = CatBoostRanker(**opt).fit(t[cols], t.target, group_id=t.feed_id)
    return m, time.monotonic() - s

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / 'abl_f15_cpu.csv')
    seeds = [int(a) for a in sys.argv[2:]] or [42, 7, 123]
    v = frame(pilot, 'dev')
    t = frame(order[:16], 'train')
    print('train', len(t), t.feed_id.nunique(), 'dev', len(v), v.feed_id.nunique(), flush=True)
    variants = {'all': fields, 'without_f1_f5': [k for k in fields if k not in basic], 'only_f1_f5': basic + ['category_id']}
    rows, per = [], {}
    for seed in seeds:
        for name, cols in variants.items():
            m, sec = fit(t, cols, seed)
            for end in (30, 60, 120):
                s = m.predict(v[cols], ntree_end=end, thread_count=4)
                nd, h5 = measure(v, s)
                h12 = measure(v, s, 12)[1]
                rows.append(dict(variant=name, seed=seed, features=len(cols), trees=end, seconds=round(sec, 1),
                                 ndcg=nd.mean(), hit5=h5.mean() * 1000, hit12=h12.mean() * 1000))
                if end == 120: per[(name, seed)] = nd
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    rand = measure(v)[0]
    extra = []
    for seed in seeds:
        for name in ('without_f1_f5', 'only_f1_f5'):
            d = per[(name, seed)] - per[('all', seed)]
            lo, hi = interval(v, d)
            extra.append(dict(variant=name + ' − all', seed=seed, trees=120, ndcg=d.mean(), ci_low=lo, ci_high=hi))
    extra.append(dict(variant='random', seed=0, trees=0, ndcg=rand.mean()))
    pd.concat([pd.DataFrame(rows), pd.DataFrame(extra)]).to_csv(out, index=False)
    print(pd.DataFrame(extra), flush=True)
