"""Данные Olist, временные выборки, дневной отбор и сценарные издержки."""
from pathlib import Path
import hashlib
import gzip
import urllib.request
from tempfile import NamedTemporaryFile
import numpy as np
import pandas as pd

SEED = 42
DATA_SHA256 = '10a47b831dc867b278035e6c85fa9dddf63ec6e0d8efb8516ed2faac6597aee0'
DATA_PATH = Path(__file__).resolve().parent / 'data' / 'olist_final.csv.gz'
DATA_URL = 'https://raw.githubusercontent.com/JustJay7/olist-late-delivery/7f2445cf7d6a37a5fad07a5b4d252ec49b0cb805/data/processed/olist_final.csv'
DATE_COLS = ['order_purchase_timestamp', 'order_approved_at', 'order_delivered_customer_date', 'order_estimated_delivery_date']
NUMERIC = ['promised_days_from_approval', 'approval_lag_hours', 'purchase_weekday', 'purchase_hour',
           'item_count', 'distinct_product_count', 'seller_count', 'total_price', 'total_freight',
           'mean_product_weight_g', 'max_product_weight_g', 'total_product_volume_cm3',
           'mean_distance_km', 'max_distance_km', 'same_state_item_share', 'freight_to_price_ratio']
CATEGORICAL = ['customer_state', 'any_seller_state', 'primary_product_category']
FEATURES = NUMERIC + CATEGORICAL
VAL_START = pd.Timestamp('2018-01-01')
VAL_END = pd.Timestamp('2018-02-01')
TEST_START = pd.Timestamp('2018-04-01')
TEST_END = pd.Timestamp('2018-08-01')
BUDGETS = (0, .025, .05, .075, .10)
# Illustration in BRL only, not actual Olist costs. Per checked order action cost is an expected average.
SCENARIO = dict(delay_cost=100., check_cost=3., action_cost=2., prevention_rate=.5, ml_cost_per_order=.1)


def ensure_data():
    """Use local gzip or fetch the exact reference CSV once; check its content hash."""
    if DATA_PATH.is_file():
        with gzip.open(DATA_PATH, 'rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != DATA_SHA256:
                raise ValueError('Контрольная сумма не совпала. Удалите повреждённый '
                                 'data/olist_final.csv.gz и повторите запуск.')
        return DATA_PATH
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DATA_URL, timeout=120) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != DATA_SHA256:
        raise ValueError('Downloaded dataset SHA-256 mismatch; refusing to use it')
    with NamedTemporaryFile(dir=DATA_PATH.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with gzip.open(temporary, 'wb', compresslevel=3) as f:
            f.write(content)
        temporary.replace(DATA_PATH)
    finally:
        temporary.unlink(missing_ok=True)
    return DATA_PATH


def load_raw():
    path = ensure_data()
    raw = pd.read_csv(path, parse_dates=DATE_COLS, dtype={'order_id':str, 'customer_id':str})
    assert raw.order_id.is_unique
    assert raw[DATE_COLS].notna().all().all()
    assert set(raw.is_late.unique()) <= {0, 1}
    target = raw.order_delivered_customer_date.dt.normalize() > raw.order_estimated_delivery_date.dt.normalize()
    assert raw.is_late.eq(target.astype(int)).all(), 'Target mismatch'
    return raw


def prepare(raw):
    # Exclude impossible timestamp sequences from retrospective labelled cohort.
    a, d, p = raw.order_approved_at, raw.order_delivered_customer_date, raw.order_purchase_timestamp
    x = raw.loc[(d >= a) & (a >= p)].copy()
    # Suspect extremes become missing, not dropped. Zero distance is valid (same centroid).
    for col in ['mean_distance_km', 'max_distance_km']:
        x.loc[x[col].gt(4500) | x[col].lt(0), col] = np.nan
    x.loc[x.total_product_volume_cm3.le(0), 'total_product_volume_cm3'] = np.nan
    x['approval_day'] = x.order_approved_at.dt.normalize()
    deadline_end = x.order_estimated_delivery_date.dt.normalize() + pd.Timedelta(days=1)
    # A late label is known when the promised calendar day ends without delivery;
    # an on-time label is known at delivery. Assumes observable delivery status.
    x['label_known_at'] = pd.concat([x.order_delivered_customer_date, deadline_end], axis=1).min(axis=1)
    x = x.sort_values(['order_approved_at', 'order_id']).set_index('order_id', drop=False)
    assert not x.index.duplicated().any()
    return x


def split_data(x):
    a, known = x.order_approved_at, x.label_known_at
    train = x.loc[(a < VAL_START) & (known < VAL_START)].copy()
    val = x.loc[(a >= VAL_START) & (a < VAL_END)].copy()
    # Refit only after locking the settings and policy on validation.
    refit = x.loc[(a < TEST_START) & (known < TEST_START)].copy()
    test = x.loc[(a >= TEST_START) & (a < TEST_END)].copy()
    assert val.label_known_at.max() < TEST_START
    assert train.label_known_at.max() < VAL_START and refit.label_known_at.max() < TEST_START
    assert not set(train.index) & set(val.index)
    assert not set(refit.index) & set(test.index)
    assert set(val.index).issubset(refit.index)
    return dict(train=train, val=val, refit=refit, test=test)


def features(cohort):
    # No identifiers, delivery outcome, actual dates, or label maturity timestamps in X.
    return cohort[FEATURES].copy()


def baseline_score(fit, cohort):
    # Deterministic non-ML prioritization: required average distance per promised day.
    # Distance is a centroid approximation, not the actual route length.
    # Imputation uses only the available training cohort.
    distance = cohort.mean_distance_km.fillna(fit.mean_distance_km.median())
    return (distance / cohort.promised_days_from_approval.clip(lower=1)).rename('score')


def daily_selection(cohort, score, budget=.10):
    if not 0 <= budget <= .10 + 1e-12:
        raise ValueError('Daily budget must be in [0, 0.10]')
    if not isinstance(score, pd.Series) or not score.index.is_unique or set(score.index) != set(cohort.index):
        raise ValueError('Score must be a Series with exactly the cohort order_id index')
    s = score.reindex(cohort.index).astype(float)
    if not np.isfinite(s).all():
        raise ValueError('Non-finite score')
    tab = pd.DataFrame({'day':cohort.approval_day, 'score':s, 'tie_id':cohort.order_id})
    tab = tab.sort_values(['day','score','tie_id'], ascending=[True,False,True])
    g = tab.groupby('day', sort=False)
    k = np.floor(g.score.transform('size') * budget + 1e-12).astype(int)
    chosen = g.cumcount() < k
    return chosen.reindex(cohort.index).rename('selected')


def evaluate(cohort, score, budget=.10, scenario=None, is_ml=False):
    params = SCENARIO if scenario is None else scenario
    sel = daily_selection(cohort,score,budget)
    y = cohort.is_late.eq(1)
    tp, fp, fn, tn = int((sel&y).sum()), int((sel&~y).sum()), int((~sel&y).sum()), int((~sel&~y).sum())
    n, k = len(y), tp+fp
    cd, ca, cb, q, cm = (params[z] for z in ('delay_cost','check_cost','action_cost','prevention_rate','ml_cost_per_order'))
    if not 0 <= q <= 1 or min(cd,ca,cb,cm)<0:
        raise ValueError('Invalid economic parameters')
    # Expected cost by cell: TP=ca+cb+(1-q)*cd, FP=ca+cb, FN=cd, TN=0.
    # No ML deployment when budget=0. ML cost applies per scored order otherwise.
    ml_cost = n*cm if is_ml and budget>0 else 0.
    cost = k*(ca+cb) + (fn+(1-q)*tp)*cd + ml_cost
    return dict(budget=budget, orders=n, checked=k, TP=tp, FP=fp, FN=fn, TN=tn,
                recall=tp/(tp+fn) if tp+fn else np.nan, precision=tp/k if k else np.nan,
                checks_per_late=k/tp if tp else np.nan,
                expected_prevented=q*tp, total_cost_BRL=cost,
                saving_vs_no_control_BRL=(tp+fn)*cd-cost,
                cost_per_1000_orders_BRL=1000*cost/n)


def budget_grid(cohort, score, scenario=None, is_ml=False):
    return pd.DataFrame([evaluate(cohort,score,b,scenario,is_ml) for b in BUDGETS])


def choose_budget(cohort, score, scenario=None, is_ml=False):
    # Validation only. Tie: lower volume of reviews.
    grid = budget_grid(cohort,score,scenario,is_ml)
    return float(grid.sort_values(['total_cost_BRL','budget']).iloc[0].budget)


def expected_random_hits(cohort, budget=.10):
    daily = cohort.groupby('approval_day').is_late.agg(['size','sum'])
    return float((np.floor(daily['size']*budget + 1e-12)*daily['sum']/daily['size']).sum())
