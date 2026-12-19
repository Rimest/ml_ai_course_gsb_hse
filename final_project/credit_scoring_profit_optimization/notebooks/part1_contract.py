"""Единый контракт первой части. Не передавать экономику/метки в признаки.
Используется в ноутбуке, при обучении и при финальной оценке. Python 3.10+.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

SEED = 42
FUNDING_RATE = .05
OPERATING_COST = 200.
LAG_MONTHS = 4
SNAPSHOT = pd.Timestamp('2019-04-01')  # приблизительно, не точная дата среза
SPLITS = ['train', 'val_model', 'val_cal', 'val_rule', 'test']
FINANCE = ['funded_amnt','total_rec_prncp','total_rec_int','total_rec_late_fee',
           'recoveries','collection_recovery_fee','total_pymnt','last_pymnt_d']


def number(s):
    if pd.api.types.is_numeric_dtype(s):
        n = pd.to_numeric(s,errors='coerce').astype(float)
    else:
        n = pd.to_numeric(s.astype('string').str.strip().str.replace('%','',regex=False)
                          .str.replace(',','',regex=False),errors='coerce').astype(float)
    return n.where(np.isfinite(n))


def clean_text(s):
    return s.astype('string').str.strip().replace('', pd.NA)


def loan_economics(frame, funding_rate=FUNDING_RATE, operating_cost=OPERATING_COST,
                   lag_months=LAG_MONTHS, include_recoveries=True):
    """Номинальная наблюдаемая прибыль условного кредитора, не прогноз.
    Допущения одинаковы на всех split; неизвестные фактические компоненты не импутируются.
    """
    if not (np.isfinite(funding_rate) and funding_rate >= 0 and
            np.isfinite(operating_cost) and operating_cost >= 0 and
            np.isfinite(lag_months) and lag_months >= 0):
        raise ValueError('Некорректные сценарные расходы')
    e = frame[['loan_id','split','y','issue_month']+FINANCE].copy()
    e = checked_ids(e, 'finance')
    check_labels(e)
    e['issue_month'] = pd.to_datetime(e['issue_month'], errors='coerce')
    for c in FINANCE[:-1]:
        e[c] = number(e[c])
    A,P,I,F,R,RC = [e[c] for c in FINANCE[:6]]
    issue = e['issue_month']
    last = pd.to_datetime(e['last_pymnt_d'],format='%b-%Y',errors='coerce')
    raw_m = 12*(last.dt.year-issue.dt.year)+last.dt.month-issue.dt.month
    age = 12*(SNAPSHOT.year-issue.dt.year)+SNAPSHOT.month-issue.dt.month
    no_date = e['y'].eq(1)&clean_text(e['last_pymnt_d']).isna()&P.eq(0)&I.eq(0)&F.eq(0)
    valid_date = age.ge(0)&((raw_m.notna()&raw_m.ge(0)&raw_m.le(age))|no_date)
    m = raw_m.clip(lower=1).mask(no_date,0)
    B = (A-P).clip(lower=0,upper=A)
    d = pd.Series(np.where(e['y'].eq(1),lag_months,0),index=e.index).clip(upper=(age-m).clip(lower=0))
    e['exposure_years'] = ((A+B)/2*m+B*d)/12
    needed = FINANCE[:6]
    valid_amounts = np.isfinite(e[needed]).all(axis=1)&e[needed].ge(0).all(axis=1)&A.gt(0)&P.le(A+1)
    e['valid_amounts'] = valid_amounts; e['valid_date'] = valid_date
    e['payment_gap'] = e['total_pymnt']-(P+I+F+R)
    e['payment_gap_flag'] = e['payment_gap'].abs().gt(1)|e['payment_gap'].isna()
    e['paid_principal_gap_flag'] = e['y'].eq(0)&(A-P).abs().gt(1)
    e['recovery_fee_flag'] = RC.gt(R+1)
    e['negative_credit_loss_flag'] = (A-P-R+RC).lt(-1)
    e['econ_valid'] = valid_date&valid_amounts&np.isfinite(e['exposure_years'])
    e['credit_loss'] = A-P-(R-RC if include_recoveries else 0)
    e['interest'] = I; e['late_fee'] = F
    e['funding_cost'] = funding_rate*e['exposure_years']; e['operating_cost'] = operating_cost
    e['profit'] = (I+F-e['credit_loss']-e['funding_cost']-operating_cost).where(e['econ_valid'])
    return e


def checked_ids(frame, name):
    if not frame.columns.is_unique or 'loan_id' not in frame:
        raise ValueError(f'{name}: нужен уникальный столбец loan_id')
    frame = frame.copy()
    frame['loan_id'] = clean_text(frame['loan_id'])
    if frame['loan_id'].isna().any() or frame['loan_id'].duplicated().any():
        raise ValueError(f'{name}: пустой или повторяющийся loan_id')
    return frame


def read_table(path):
    # ID всегда строка; пустые значения — NaN, буквальные категории не теряются.
    return checked_ids(pd.read_csv(path, dtype={'loan_id':'string'},
                                  keep_default_na=False, na_values=['']), str(path))


def exact_join(left, right, name='join'):
    """Равные множества ID; никакого silent inner join и выравнивания по позиции."""
    a,b = checked_ids(left, name+' left'),checked_ids(right,name+' right')
    ai,bi = pd.Index(a['loan_id']),pd.Index(b['loan_id'])
    missing,extra = ai.difference(bi),bi.difference(ai)
    if len(missing) or len(extra):
        raise ValueError(f'{name}: отсутствуют {len(missing)} ID, лишних {len(extra)}; '
                         f'примеры {list(missing[:3])}, {list(extra[:3])}')
    overlap = (set(a.columns)&set(b.columns))-{'loan_id'}
    if overlap:
        raise ValueError(f'{name}: конфликт столбцов {sorted(overlap)}')
    result = a.merge(b, on='loan_id', how='left', validate='one_to_one', sort=False)
    if len(result)!=len(a) or not result['loan_id'].equals(a['loan_id'].reset_index(drop=True)):
        raise RuntimeError(f'{name}: нарушен порядок/размер')
    return result


def check_labels(frame):
    if not frame['y'].isin([0,1]).all():
        raise ValueError('Метки должны быть 0/1 без пропусков')
    if 'split' in frame and not frame['split'].isin(SPLITS).all():
        raise ValueError('Неизвестный split')


def read_splits(handoff):
    s = read_table(Path(handoff)/'splits.csv.gz')
    if set(s.columns)!= {'loan_id','issue_month','split'} or not s['split'].isin(SPLITS).all():
        raise ValueError('Некорректная схема splits')
    d = pd.to_datetime(s['issue_month'],errors='coerce')
    y,m = d.dt.year,d.dt.month
    expected = np.select([y.between(2011,2013),y.eq(2014)&m.le(6),y.eq(2014)&m.between(7,9),
                          y.eq(2014)&m.ge(10),y.eq(2015)],SPLITS,default='INVALID')
    if d.isna().any() or not np.array_equal(expected,s['split'].to_numpy()):
        raise ValueError('Split не соответствует зафиксированной дате выдачи')
    return s


def read_manifest(handoff):
    manifest = json.loads((Path(handoff)/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('contract_version') != '2.0':
        raise ValueError('Несовместимая версия контракта; нужен пакет 2.0')
    return manifest


def load_development(handoff):
    """Объединённая таблица для обучения. Для X брать ТОЛЬКО manifest.selected_features."""
    h=Path(handoff); manifest=read_manifest(h)
    x=read_table(h/'features_dev.csv.gz'); t=read_table(h/'targets_dev.csv.gz')
    s=read_splits(h); s=s.loc[s['split'].ne('test')]
    allowed=manifest['selected_features']
    if set(x.columns)!=set(['loan_id']+allowed) or set(t.columns)!= {'loan_id','y'}:
        raise ValueError('Нарушена схема признаков или меток')
    if len(set(allowed))!=len(allowed) or set(allowed)&{'loan_id','y','split','issue_month','profit','econ_valid'}:
        raise ValueError('Недопустимый whitelist')
    z=exact_join(exact_join(x,t,'features + targets'),s,'development + splits')
    check_labels(z)
    actual=z['split'].value_counts().to_dict()
    expected={k:v for k,v in manifest['split_counts'].items() if k!='test'}
    if actual!=expected:
        raise ValueError(f'Размеры development не соответствуют manifest: {actual}')
    return z


def load_dev_economics(handoff, split='val_rule'):
    """Явный join economics + targets + splits. Передаём полную когорту, включая invalid economics."""
    if split not in SPLITS[:-1]:
        raise ValueError('Только development; test загружается отдельно после заморозки')
    h=Path(handoff)
    e=read_table(h/'economics_dev.csv.gz'); t=read_table(h/'targets_dev.csv.gz')
    if set(t.columns)!= {'loan_id','y'} or set(e.columns)&{'y','split','issue_month'}:
        raise ValueError('Нарушена схема отдельных targets/economics')
    s=read_splits(h); s=s.loc[s['split'].ne('test')]
    z=exact_join(exact_join(e,t,'economics + targets'),s,'economics + splits')
    check_labels(z)
    return z.loc[z['split'].eq(split)].copy()


def load_test_features(handoff):
    h=Path(handoff); x=read_table(h/'features_test.csv.gz'); s=read_splits(h)
    if set(x.columns)!=set(['loan_id']+read_manifest(h)['selected_features']):
        raise ValueError('Нарушена схема test-признаков')
    return exact_join(x,s.loc[s['split'].eq('test')],'test features + splits')


def load_final_test(handoff, final_only, *, frozen=False, **scenario):
    """Вызывать только в общем финальном прогоне после фиксации моделей и правил.
    frozen — явное подтверждение протокола, не криптографическая защита.
    """
    if not frozen:
        raise ValueError('Сначала зафиксируйте все модели, калибровщики и пороги')
    h,f=Path(handoff),Path(final_only)
    s=read_splits(h); s=s.loc[s['split'].eq('test')]
    t=read_table(f/'targets_test.csv.gz'); e=read_table(f/'finance_test.csv.gz')
    if set(t.columns)!={'loan_id','y'} or set(e.columns)!=set(['loan_id']+FINANCE):
        raise ValueError('Нарушена схема закрытого test')
    z=exact_join(exact_join(e,t,'test finance + targets'),s,'test + splits')
    check_labels(z)
    return loan_economics(z,**scenario)


def policy_frame(econ,pred):
    required={'loan_id','split','y','econ_valid','profit','funded_amnt','credit_loss',
              'interest','late_fee','funding_cost','operating_cost'}
    if not required<=set(econ.columns) or not {'loan_id','p_default'}<=set(pred.columns):
        raise ValueError('Неполная схема экономики/прогнозов')
    if econ['split'].nunique(dropna=False)!=1 or len(econ)==0:
        raise ValueError('Передать ровно один непустой split и одну модель')
    if 'model' in pred and pred['model'].nunique(dropna=False)!=1:
        raise ValueError('Передать прогнозы одной модели')
    z=exact_join(econ,pred[['loan_id','p_default']],'policy: economics + predictions')
    check_labels(z)
    p=pd.to_numeric(z['p_default'],errors='coerce')
    if not (np.isfinite(p)&p.between(0,1)).all():
        raise ValueError('p_default вне [0,1] или отсутствует')
    z['p_default']=p
    if not z['econ_valid'].isin([True,False]).all():
        raise ValueError('econ_valid должен быть bool')
    ok=z['econ_valid'].astype(bool)
    cols=['profit','funded_amnt','credit_loss','interest','late_fee','funding_cost','operating_cost']
    if not ok.any() or not np.isfinite(z.loc[ok,cols].to_numpy(dtype=float)).all():
        raise ValueError('Нет валидной экономики или пропуски в валидных строках')
    if z.loc[~ok,'profit'].notna().any():
        raise ValueError('Невалидная экономика не должна иметь рассчитанную прибыль')
    return z,ok


def evaluate_policy(econ,pred,threshold,reject_all=False):
    if not (np.isfinite(threshold) and 0<=threshold<=1):
        raise ValueError('Порог должен быть в [0,1]')
    z,ok=policy_frame(econ,pred)
    approved=z['p_default'].le(threshold)&(not reject_all)
    a=z.loc[ok&approved]
    base=float(z.loc[ok,'profit'].sum()); ml=float(a['profit'].sum())
    funded=float(a['funded_amnt'].sum())
    effect=ml-base
    if not np.isclose(effect,-z.loc[ok&~approved,'profit'].sum(),atol=1e-6):
        raise RuntimeError('Не сходится контроль эффекта')
    return dict(split=str(z['split'].iloc[0]),threshold=float(threshold),reject_all=bool(reject_all),
                n=len(z),econ_n=int(ok.sum()),coverage_pct=100*ok.mean(),approved_n=int(approved.sum()),
                econ_approved_n=int((ok&approved).sum()),approval_rate=float(approved.mean()),
                econ_approval_rate=float(approved.loc[ok].mean()),
                default_rate_approved=float(z.loc[approved,'y'].mean()),
                funded_usd=funded,credit_loss_usd=float(a['credit_loss'].sum()),
                interest_usd=float(a['interest'].sum()),late_fee_usd=float(a['late_fee'].sum()),
                funding_cost_usd=float(a['funding_cost'].sum()),operating_cost_usd=float(a['operating_cost'].sum()),
                profit_baseline_usd=base,profit_ml_usd=ml,effect_usd=effect,
                profit_per_funded_dollar=ml/funded if funded>0 else np.nan,
                effect_pct_of_baseline=100*effect/base if base>0 else np.nan)


def choose_threshold(econ,pred,min_approval=0.):
    """Только val_rule. Фиксированная сетка 0..1, шаг 0.01; дополнительно reject_all.
    Один join; при равной прибыли выбираем больше одобрений, затем больший порог.
    Ограничение относится ко всем кандидатам val_rule, не только к валидной экономике.
    """
    if not 0<=min_approval<=1: raise ValueError('min_approval вне [0,1]')
    z,ok=policy_frame(econ,pred)
    if z['split'].iloc[0]!='val_rule':
        raise ValueError('Порог можно выбирать только на val_rule')
    p=z['p_default'].to_numpy(); order=np.argsort(p,kind='stable')
    gains=np.where(ok,z['profit'].fillna(0),0.)[order]
    cumulative=np.r_[0.,np.cumsum(gains)]
    thresholds=np.linspace(0,1,101); n=np.searchsorted(p[order],thresholds,side='right')
    table=pd.DataFrame({'threshold':thresholds,'reject_all':False,'approved_n':n,
                        'approval_rate':n/len(z),'profit_ml_usd':cumulative[n]})
    table=pd.concat([table,pd.DataFrame([{'threshold':0.,'reject_all':True,'approved_n':0,
                        'approval_rate':0.,'profit_ml_usd':0.}])],ignore_index=True)
    table['effect_usd']=table['profit_ml_usd']-float(z.loc[ok,'profit'].sum())
    best=table.loc[table['approval_rate'].ge(min_approval)].sort_values(
        ['profit_ml_usd','approved_n','threshold'],ascending=False).iloc[0]
    rule={'threshold':float(best['threshold']),'reject_all':bool(best['reject_all'])}
    result=evaluate_policy(econ,pred,**rule)
    if not np.isclose(result['profit_ml_usd'],best['profit_ml_usd'],atol=1e-6):
        raise RuntimeError('Перебор порогов не совпал с оценкой')
    return rule,table,result
