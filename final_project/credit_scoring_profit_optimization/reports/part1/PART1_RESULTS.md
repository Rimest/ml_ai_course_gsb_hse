# Часть 1 — результаты расчёта на Lending Club

## 1. Постановка

Дополнительный кредитный фильтр на исторических выдачах; target — итоговое списание кредита с договорным сроком 36 месяцев; выборка 2011–2015. Test не используется для настройки.

## 2. Качество и отбор

| check | n |
| --- | --- |
| raw_rows | 2260701 |
| valid_issue_date | 2260668 |
| invalid_issue_date | 33 |
| period_all_terms | 866626 |
| period_36m | 603736 |
| cohort_missing_id | 0 |
| cohort_duplicate_id_rows | 0 |
| cohort_duplicate_projected_rows | 0 |
| labeled | 603589 |
| unresolved | 147 |
| member_id_nonmissing | 0 |
| repeat_member_ids | 0 |
| member_ids_across_splits | 0 |
| reversed_fico_dev | 0 |

| check | expected | actual | matches |
| --- | --- | --- | --- |
| raw_valid_dates | 2260668 | 2260668 | True |
| cohort_36m | 603736 | 603736 | True |
| labeled | 603589 | 603589 | True |
| train | 157993 | 157993 | True |
| validation_total | 162570 | 162570 | True |
| test | 283026 | 283026 | True |

| loan_status | n |
| --- | --- |
| Fully Paid | 1076751 |
| Current | 878317 |
| Charged Off | 268559 |
| Late (31-120 days) | 21467 |
| In Grace Period | 8436 |
| Late (16-30 days) | 4349 |
| Does not meet the credit policy. Status:Fully Paid | 1988 |
| Does not meet the credit policy. Status:Charged Off | 761 |
| Default | 40 |

| term_months | n |
| --- | --- |
| 36 | 1609754 |
| 60 | 650914 |

| year | total | resolved | resolved_pct |
| --- | --- | --- | --- |
| 2007 | 603 | 251 | 41.6252 |
| 2008 | 2393 | 1562 | 65.2737 |
| 2009 | 5281 | 4716 | 89.3013 |
| 2010 | 9156 | 8466 | 92.464 |
| 2011 | 14101 | 14101 | 100 |
| 2012 | 43470 | 43470 | 100 |
| 2013 | 100422 | 100422 | 100 |
| 2014 | 162570 | 162570 | 100 |
| 2015 | 283173 | 283026 | 99.9481 |
| 2016 | 323495 | 232353 | 71.8258 |
| 2017 | 320419 | 128538 | 40.1156 |
| 2018 | 344671 | 41268 | 11.9732 |

| year | total | resolved | unresolved | resolved_pct |
| --- | --- | --- | --- | --- |
| 2011 | 14101 | 14101 | 0 | 100 |
| 2012 | 43470 | 43470 | 0 | 100 |
| 2013 | 100422 | 100422 | 0 | 100 |
| 2014 | 162570 | 162570 | 0 | 100 |
| 2015 | 283173 | 283026 | 147 | 99.9481 |

| year | loan_status | n |
| --- | --- | --- |
| 2015 | Current | 72 |
| 2015 | In Grace Period | 9 |
| 2015 | Late (16-30 days) | 5 |
| 2015 | Late (31-120 days) | 61 |

Пустых ID: 0; строк с повторным ID: 0.

### Признаки (решения по train)

| feature | train_missing_pct | train_invalid_n | train_unique_n | use | reason |
| --- | --- | --- | --- | --- | --- |
| loan_amnt | 0 | 0 | 1175 | True | available at decision |
| int_rate | 0 | 0 | 227 | True | available at decision |
| installment | 0 | 0 | 23078 | True | available at decision |
| purpose | 0 | 0 | 13 | True | available at decision |
| annual_inc | 0 | 0 | 13325 | True | available at decision |
| emp_length | 4.6072 | 0 | 11 | True | available at decision |
| home_ownership | 0 | 0 | 5 | True | available at decision |
| verification_status | 0 | 0 | 3 | True | available at decision |
| application_type | 0 | 0 | 1 | False | constant/empty on train |
| dti | 0 | 0 | 3499 | True | available at decision |
| revol_bal | 0 | 0 | 39758 | True | available at decision |
| revol_util | 0.0658 | 0 | 1101 | True | available at decision |
| fico_range_low | 0 | 0 | 38 | True | available at decision |
| fico_range_high | 0 | 0 | 38 | True | available at decision |
| credit_history_months | 0 | 0 | 603 | True | available at decision |
| delinq_2yrs | 0 | 0 | 19 | True | available at decision |
| inq_last_6mths | 0 | 0 | 9 | True | available at decision |
| open_acc | 0 | 0 | 53 | True | available at decision |
| pub_rec | 0 | 0 | 14 | True | available at decision |
| total_acc | 0 | 0 | 85 | True | available at decision |
| mths_since_last_delinq | 58.0817 | 0 | 126 | False | >50% missing on train |
| mths_since_last_record | 90.7793 | 0 | 120 | False | >50% missing on train |

### Описательные статистики train

| feature | count | mean | std | min | 1% | 25% | 50% | 75% | 99% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| loan_amnt | 157,993 | 12,106.4734 | 7,267.8853 | 1,000 | 1,500 | 7,000 | 10,000 | 15,850 | 35,000 | 35,000 |
| int_rate | 157,993 | 12.9122 | 3.9442 | 5.42 | 6.03 | 9.99 | 12.99 | 15.61 | 22.2 | 25.89 |
| annual_inc | 157,993 | 69,564.8021 | 52,937.2183 | 5,000 | 18,000 | 42,000 | 60,000 | 85,000 | 225,000 | 7,141,778 |
| dti | 157,993 | 16.4206 | 7.6062 | 0 | 1.54 | 10.66 | 16.07 | 21.89 | 33.47 | 34.99 |
| fico_range_low | 157,993 | 698.4956 | 31.346 | 660 | 660 | 675 | 690 | 715 | 800 | 845 |
| revol_util | 157,889 | 56.7366 | 23.767 | 0 | 1.4 | 40.1 | 58.7 | 75.5 | 97.2 | 140.4 |
| credit_history_months | 157,993 | 181.5547 | 85.7065 | 36 | 49 | 124 | 165 | 223 | 453 | 785 |

### Проверка выбросов train

| feature | nonmissing_n | min | p01 | median | p99 | max | outside_1_5_IQR_n | action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| loan_amnt | 157993 | 1,000 | 1,500 | 10,000 | 35,000 | 35,000 | 5839 | retain valid values |
| int_rate | 157993 | 5.42 | 6.03 | 12.99 | 22.2 | 25.89 | 305 | retain valid values |
| installment | 157993 | 30.16 | 51.1436 | 348.18 | 1,218.61 | 1,408.13 | 5818 | retain valid values |
| annual_inc | 157993 | 5,000 | 18,000 | 60,000 | 225,000 | 7,141,778 | 7101 | retain valid values |
| dti | 157993 | 0 | 1.54 | 16.07 | 33.47 | 34.99 | 0 | retain valid values |
| revol_bal | 157993 | 0 | 201 | 11,141 | 73,157.16 | 2,568,995 | 7781 | retain valid values |
| revol_util | 157889 | 0 | 1.4 | 58.7 | 97.2 | 140.4 | 1 | retain valid values |
| fico_range_low | 157993 | 660 | 660 | 690 | 800 | 845 | 4587 | retain valid values |
| fico_range_high | 157993 | 664 | 664 | 694 | 804 | 850 | 4587 | retain valid values |
| credit_history_months | 157993 | 36 | 49 | 165 | 453 | 785 | 5510 | retain valid values |
| delinq_2yrs | 157993 | 0 | 0 | 0 | 3 | 29 | 23782 | retain valid values |
| inq_last_6mths | 157993 | 0 | 0 | 0 | 4 | 8 | 11591 | retain valid values |
| open_acc | 157993 | 0 | 3 | 10 | 24 | 62 | 2784 | retain valid values |
| pub_rec | 157993 | 0 | 0 | 0 | 1 | 54 | 14568 | retain valid values |
| total_acc | 157993 | 2 | 5 | 22 | 56 | 105 | 2682 | retain valid values |

### Категориальные признаки train

| value | n | charged_off | default_rate | feature | share_pct |
| --- | --- | --- | --- | --- | --- |
| car | 2187 | 207 | 0.0947 | purpose | 1.3842 |
| credit_card | 37337 | 3984 | 0.1067 | purpose | 23.6321 |
| debt_consolidation | 88484 | 11428 | 0.1292 | purpose | 56.005 |
| home_improvement | 8792 | 949 | 0.1079 | purpose | 5.5648 |
| house | 927 | 116 | 0.1251 | purpose | 0.5867 |
| major_purchase | 3756 | 358 | 0.0953 | purpose | 2.3773 |
| medical | 1621 | 255 | 0.1573 | purpose | 1.026 |
| moving | 1201 | 195 | 0.1624 | purpose | 0.7602 |
| other | 8359 | 1365 | 0.1633 | purpose | 5.2907 |
| renewable_energy | 152 | 26 | 0.1711 | purpose | 0.0962 |
| small_business | 2613 | 563 | 0.2155 | purpose | 1.6539 |
| vacation | 1045 | 152 | 0.1455 | purpose | 0.6614 |
| wedding | 1519 | 182 | 0.1198 | purpose | 0.9614 |
| 1 year | 10384 | 1272 | 0.1225 | emp_length | 6.5724 |
| 10+ years | 46808 | 5385 | 0.115 | emp_length | 29.6266 |
| 2 years | 14350 | 1813 | 0.1263 | emp_length | 9.0827 |
| 3 years | 12593 | 1584 | 0.1258 | emp_length | 7.9706 |
| 4 years | 9892 | 1210 | 0.1223 | emp_length | 6.261 |
| 5 years | 12311 | 1525 | 0.1239 | emp_length | 7.7921 |
| 6 years | 10123 | 1332 | 0.1316 | emp_length | 6.4072 |
| 7 years | 9110 | 1171 | 0.1285 | emp_length | 5.7661 |
| 8 years | 7287 | 914 | 0.1254 | emp_length | 4.6122 |
| 9 years | 5716 | 697 | 0.1219 | emp_length | 3.6179 |
| < 1 year | 12140 | 1562 | 0.1287 | emp_length | 7.6839 |
| Unknown | 7279 | 1315 | 0.1807 | emp_length | 4.6072 |
| MORTGAGE | 75212 | 7870 | 0.1046 | home_ownership | 47.6046 |
| NONE | 35 | 6 | 0.1714 | home_ownership | 0.0222 |
| OTHER | 40 | 7 | 0.175 | home_ownership | 0.0253 |
| OWN | 13339 | 1771 | 0.1328 | home_ownership | 8.4428 |
| RENT | 69367 | 10126 | 0.146 | home_ownership | 43.9051 |
| Not Verified | 64025 | 7740 | 0.1209 | verification_status | 40.5239 |
| Source Verified | 35585 | 4420 | 0.1242 | verification_status | 22.5231 |
| Verified | 58383 | 7620 | 0.1305 | verification_status | 36.9529 |

## 3. Временное разбиение

| split | n |
| --- | --- |
| train | 157993 |
| val_model | 71955 |
| val_cal | 40595 |
| val_rule | 50020 |
| test | 283026 |

| split | n | charged_off | default_rate |
| --- | --- | --- | --- |
| train | 157993 | 19780 | 0.1252 |
| val_model | 71955 | 9515 | 0.1322 |
| val_cal | 40595 | 5533 | 0.1363 |
| val_rule | 50020 | 7267 | 0.1453 |

Валидация ретроспективная: даты получения итоговых меток не установлены; не имитация реального исторического запуска.

## 4. Экономика и бизнес-baseline

Условный кредитор, номинальные USD. Profit = проценты + штрафы − чистые кредитные потери − фондирование − операционные расходы. Параметры сценарные: 5% годовых, $200, лаг списания 4 месяца.

| split | n | econ_n | coverage_pct | funded_amnt_usd | interest_usd | late_fee_usd | credit_loss_usd | funding_cost_usd | operating_cost_usd | profit_usd | loss_making_n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 157993 | 157993 | 100 | 1,912,292,150 | 322,343,105.89 | 123,148.8116 | 119,487,666.9054 | 107,309,517.8186 | 31,598,600 | 64,070,469.9776 | 27877 |
| val_model | 71955 | 71955 | 100 | 914,338,375 | 147,100,466.3 | 58,902.07 | 57,874,680.2512 | 49,884,946.7794 | 14,391,000 | 25,008,741.3394 | 11907 |
| val_cal | 40595 | 40595 | 100 | 509,787,900 | 78,469,449.15 | 41,998.5 | 34,441,906.4248 | 27,562,224.27 | 8,119,000 | 8,388,316.9552 | 7377 |
| val_rule | 50020 | 50020 | 100 | 621,914,475 | 91,720,516.91 | 58,688.31 | 44,625,708.8752 | 33,759,878.2017 | 10,004,000 | 3,389,618.1431 | 10048 |
| development_total | 320563 | 320563 | 100 | 3,958,332,900 | 639,633,538.25 | 282,737.6917 | 256,429,962.4566 | 218,516,567.0697 | 64,112,600 | 100,857,146.4154 | 57209 |

### Чувствительность (development)

| scenario | econ_n | baseline_profit_usd |
| --- | --- | --- |
| base | 320563 | 100,857,146.4154 |
| funding_3pct | 320563 | 188,263,773.2432 |
| funding_7pct | 320563 | 13,450,519.5875 |
| funding_9pct | 320563 | -73,956,107.2404 |
| cost_100 | 320563 | 132,913,446.4154 |
| cost_300 | 320563 | 68,800,846.4154 |
| lag_0 | 320563 | 105,659,717.6564 |
| lag_6 | 320563 | 98,455,860.7949 |
| no_recoveries | 320563 | 69,132,829.022 |

## 5. ML-baseline

| split | n | p_constant | roc_auc | gini | average_precision | brier | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 157993 | 0.1252 | 0.5 | 0 | 0.1252 | 0.1095 | 0.3772 |
| val_model | 71955 | 0.1252 | 0.5 | 0 | 0.1322 | 0.1148 | 0.3908 |
| val_cal | 40595 | 0.1252 | 0.5 | 0 | 0.1363 | 0.1178 | 0.3987 |
| val_rule | 50020 | 0.1252 | 0.5 | 0 | 0.1453 | 0.1246 | 0.4162 |

### Исторические ориентиры (не одинаковое N при пропусках)

| split | benchmark | n | coverage_pct | roc_auc | average_precision |
| --- | --- | --- | --- | --- | --- |
| train | FICO (negative) | 157993 | 100 | 0.6002 | 0.1607 |
| train | Lending Club sub_grade | 157993 | 100 | 0.6383 | 0.184 |
| val_model | FICO (negative) | 71955 | 100 | 0.5901 | 0.1629 |
| val_model | Lending Club sub_grade | 71955 | 100 | 0.649 | 0.2017 |
| val_cal | FICO (negative) | 40595 | 100 | 0.6045 | 0.1732 |
| val_cal | Lending Club sub_grade | 40595 | 100 | 0.6572 | 0.213 |
| val_rule | FICO (negative) | 50020 | 100 | 0.5945 | 0.1802 |
| val_rule | Lending Club sub_grade | 50020 | 100 | 0.6759 | 0.2428 |

## 6. Rejected

complete

| year | Accepted | Rejected |
| --- | --- | --- |
| 2011 | 21721 | 217792 |
| 2012 | 53367 | 337277 |
| 2013 | 134814 | 760942 |
| 2014 | 235629 | 1933700 |
| 2015 | 421095 | 2859379 |

| check | n |
| --- | --- |
| raw_rows | 27648741 |
| invalid_date | 0 |
| period_rows | 6109090 |

Сравнение по сумме, DTI, стажу и штату: accepted_rejected_comparison.csv и графики. Не присваиваем target, не трактуем отношение записей как approval rate, не сравниваем Risk_Score с FICO без подтверждения шкалы.

## 7. Что проверить перед моделированием

Сохранённые features/targets/splits/economics успешно соединены по loan_id; контроль выдачи всем/отказа всем прошёл.

- negative_credit_loss_flag: 21 записей development; проверить характер расхождений, не считать их автоматически ошибками.

- member_id не заполнен либо отсутствует; нельзя проверить повторных заёмщиков между split.

## 8. Критерий успеха

ROC-AUC лучше константы; выбранная на val_rule политика даёт положительный эффект на test при осмысленном объёме выдач. Ни ML-эффект, ни test-прибыль пока не рассчитаны.

## 9. Воспроизводимость

SHA-256, параметры, whitelist и версии Python/pandas/numpy в handoff/manifest.json. Источник: https://www.kaggle.com/datasets/wordsforthewise/lending-club. Методология: ML_PART_1_FINAL.md; контракт: part1_contract.py (2.0). ИИ использован для подготовки и синтетических проверок кода; результаты получены выполнением на CSV.

### Сравнение распределений, %: amount_usd

| bucket | Accepted | Rejected |
| --- | --- | --- |
| (0;5k) | 8.2005 | 25.7561 |
| 40k+ | 0 | 1.0979 |
| Unknown | 0 | 0 |
| [10k;15k) | 24.2497 | 15.1314 |
| [15k;20k) | 17.1718 | 10.0174 |
| [20k;30k) | 20.5412 | 14.0486 |
| [30k;40k) | 7.7561 | 12.4535 |
| [5k;10k) | 22.0808 | 21.495 |

### Сравнение распределений, %: dti_pct

| bucket | Accepted | Rejected |
| --- | --- | --- |
| 0–<10 | 17.3584 | 26.3879 |
| 100+ | 0.001 | 2.8937 |
| 10–<20 | 42.1954 | 21.405 |
| 20–<30 | 31.0713 | 15.937 |
| 30–<40 | 9.3646 | 11.2445 |
| 40–<50 | 0.0053 | 7.2847 |
| 50–<100 | 0.0038 | 6.8847 |
| Unknown | 0.0002 | 7.9626 |

### Сравнение распределений, %: employment_years

| bucket | Accepted | Rejected |
| --- | --- | --- |
| 10+ | 33.1834 | 2.3778 |
| 1–2 | 15.1515 | 1.3215 |
| 3–5 | 19.9239 | 6.6253 |
| 6–9 | 18.8018 | 1.2881 |
| <1 | 7.8066 | 86.3875 |
| Unknown | 5.1328 | 1.9999 |

![01_cohort_maturity](01_cohort_maturity.png)

![02_default_rate](02_default_rate.png)

![03_missingness](03_missingness.png)

![04_train_distributions](04_train_distributions.png)

![05_fico_risk](05_fico_risk.png)

![06_rejected_amount_usd](06_rejected_amount_usd.png)

![06_rejected_dti_pct](06_rejected_dti_pct.png)

![06_rejected_employment_years](06_rejected_employment_years.png)
