"""Проверка передачи данных: фиксированная логистическая регрессия, только train/val_model.
Не подбирает параметры, не открывает test, val_cal или val_rule для оценки.
Запуск из папки проекта: python tests/model_smoke_test.py
"""
import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff', type=Path, default=ROOT/'outputs'/'part1_final'/'handoff')
    args = parser.parse_args()
    handoff = args.handoff.resolve()
    # Use the project module if available; permit running alongside a handoff archive.
    module_dir = ROOT/'notebooks'
    if not (module_dir/'part1_contract.py').is_file():
        module_dir = handoff
    sys.path.insert(0, str(module_dir))
    from part1_contract import (load_development, read_manifest, load_dev_economics,
                                evaluate_policy)

    manifest = read_manifest(handoff)
    if not manifest.get('control_counts_match', False):
        print('WARNING: контрольные размеры не совпали; это тестовый/иной датасет.')
    features = manifest['selected_features']
    cat = manifest['categorical_features']
    num = [c for c in features if c not in cat]
    if not set(cat) <= set(features):
        raise ValueError('Некорректный список категориальных признаков')
    df = load_development(handoff)
    tr = df.loc[df['split'].eq('train')].copy()
    va = df.loc[df['split'].eq('val_model')].copy()
    del df
    if tr.empty or va.empty or tr['y'].nunique() != 2 or va['y'].nunique() != 2:
        raise ValueError('Train и val_model должны содержать оба класса')

    def prepare(frame):
        x = frame[features].copy()
        for c in num:
            x[c] = pd.to_numeric(x[c], errors='raise').astype(float)
            if np.isinf(x[c]).any():
                raise ValueError(f'Бесконечное значение: {c}')
        for c in cat:
            x[c] = x[c].astype('string').fillna('__MISSING__').astype(str)
        return x

    transformers = []
    if num:
        transformers.append(('numeric', Pipeline([
            ('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), num))
    if cat:
        transformers.append(('categorical', OneHotEncoder(handle_unknown='ignore'), cat))
    model = Pipeline([
        ('preprocess', ColumnTransformer(transformers)),
        ('model', LogisticRegression(max_iter=1000, random_state=42)),
    ])
    Xtr, Xva = prepare(tr), prepare(va)
    print(f'Train: {len(tr):,}; val_model: {len(va):,}; признаков: {len(features)}', flush=True)
    start = perf_counter()
    model.fit(Xtr, tr['y'].astype(int))
    elapsed = perf_counter()-start
    p = model.predict_proba(Xva)[:, 1]
    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
    print(f'ROC-AUC val_model: {roc_auc_score(va.y,p):.6f}')
    print(f'Average precision: {average_precision_score(va.y,p):.6f}')
    print(f'Brier score: {brier_score_loss(va.y,p):.6f}')
    print(f'Время fit (сек): {elapsed:.2f}')

    # Check economic join on the same validation cohort; fixed thresholds only.
    # 0.15 is an illustrative smoke-test rule, not optimized or recommended.
    econ = load_dev_economics(handoff, 'val_model')
    pred = va[['loan_id']].assign(p_default=p).sample(frac=1, random_state=42)
    baseline = evaluate_policy(econ, pred, 1.0)
    if not np.isclose(baseline['effect_usd'], 0):
        raise AssertionError('Ошибка проверки baseline')
    fixed = evaluate_policy(econ, pred, 0.15)
    print(f'Покрытие экономики: {baseline["coverage_pct"]:.2f}%')
    print(f'Baseline val_model: ${baseline["profit_baseline_usd"]:,.2f}')
    print(f'Контрольное правило PD <= 15% (не оптимизировано):')
    print(f'  Доля выдач среди исторических: {fixed["approval_rate"]:.2%}')
    print(f'  Прибыль: ${fixed["profit_ml_usd"]:,.2f}; эффект: ${fixed["effect_usd"]:,.2f}')
    print('PASS: обучение, прогноз и финансовая оценка по loan_id работают. Test не использован.')
    print('Это проверка конвейера, не финальная модель и не доказательство экономического эффекта на test.')


if __name__ == '__main__':
    main()
