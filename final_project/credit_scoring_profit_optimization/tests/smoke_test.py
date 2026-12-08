# Проверка на искусственных CSV в отдельном временном каталоге. Реальные данные не изменяются.
import os, json, zipfile, pathlib, numpy as np, pandas as pd, nbformat
import matplotlib
matplotlib.use('Agg')
import shutil, tempfile, atexit
package=pathlib.Path(__file__).resolve().parents[1]
original_cwd=pathlib.Path.cwd()
tmp=tempfile.TemporaryDirectory(prefix='lc_part1_smoke_')
root=pathlib.Path(tmp.name)
atexit.register(lambda: (os.chdir(original_cwd),tmp.cleanup()))
(root/'data').mkdir(); (root/'notebooks').mkdir()
shutil.copy2(package/'notebooks'/'part1_contract.py',root/'notebooks')
os.chdir(root)
nb=nbformat.read(package/'notebooks'/'01_data_and_economics.ipynb',as_version=4)
rows=[]
for j, date in enumerate(['Jan-2011','Jan-2012','Jan-2013','Jan-2014','Jul-2014','Oct-2014','Jan-2015']):
 for i in range(8):
  y=i%2; A=10000+100*i; P=A if not y else A*.35; I=2800 if not y else 1300; R=500*y
  last=pd.to_datetime(date,format='%b-%Y')+pd.DateOffset(months=12 if y else 36)
  r=dict(id=str(j*100+i+1),issue_d=date,term=' 36 months',loan_status='Charged Off' if y else 'Fully Paid',grade='A' if not y else 'B',sub_grade='A1' if not y else 'B3',addr_state='NY' if i%2 else 'CA',loan_amnt=A,int_rate=10+i,installment=300+i,purpose='credit_card' if i%2 else 'debt_consolidation',annual_inc=50000+1000*i,emp_length='10+ years' if i%2 else '< 1 year',home_ownership='RENT' if i%2 else 'MORTGAGE',verification_status='Verified' if i%2 else 'Not Verified',application_type='Individual',dti=10+i,revol_bal=1000+i,revol_util=20+i,fico_range_low=660+5*i,fico_range_high=664+5*i,earliest_cr_line='Jan-2000',delinq_2yrs=i%3,inq_last_6mths=i%4,open_acc=5+i,pub_rec=i%3,total_acc=10+i,mths_since_last_delinq=np.nan if i<6 else 3+i,mths_since_last_record=np.nan,funded_amnt=A,total_rec_prncp=P,total_rec_int=I,total_rec_late_fee=0,recoveries=R,collection_recovery_fee=0,total_pymnt=P+I+R,last_pymnt_d=last.strftime('%b-%Y'),member_id=np.nan)
  rows.append(r)
rows[40]['total_rec_int']=np.nan
rows.append({**rows[-1],'id':'9999','loan_status':'Current'})
rows.append({**rows[-1],'id':'9998','term':' 60 months','loan_status':'Fully Paid'})
rows.append({**rows[-1],'id':'9997','issue_d':None})
pd.DataFrame(rows).to_csv(root/'data/accepted_2007_to_2018Q4.csv.gz',index=False)
pd.DataFrame({'Amount Requested':[5000,10000,30000,20000], 'Application Date':['2011-01-05','2012-01-05','2014-12-05','2015-03-05'],'Debt-To-Income Ratio':['15%','-1%','50%','250%'],'Employment Length':['< 1 year','10+ years',None,'4 years'],'State':['CA','TX','NY','CA'],'Risk_Score':[600,650,500,700]}).to_csv(root/'data/rejected_2007_to_2018Q4.csv.gz',index=False)
g={}
for i,c in enumerate(nb.cells):
 if c.cell_type=='code':
  print('RUN CELL',i,flush=True)
  exec(compile(c.source,f'cell_{i}','exec'),g)
  if i==1: g['display']=lambda *args:None; g['plt'].show=lambda:None
out=root/'outputs/part1_final'
assert (out/'PART1_RESULTS.md').exists()
manifest=json.loads((out/'handoff/manifest.json').read_text())
assert manifest['rejected_status']=='complete'
assert sum(manifest['split_counts'].values())==56
assert not manifest['control_counts_match']
with zipfile.ZipFile(out/'handoff_for_sasha.zip') as z:
 assert all('final_only' not in n for n in z.namelist())
 assert not any('test_outcomes' in n for n in z.namelist())
 x=pd.read_csv(z.open('handoff/features_test.csv.gz'),compression='gzip')
 assert not any(c in x.columns for c in ['y','loan_status','profit','grade','sub_grade','funded_amnt','issue_month','split'])
print('SMOKE TEST PASSED',manifest['split_counts'])

from part1_contract import *
h=out/'handoff'; f=out/'final_only'
assert len(load_development(h))==48
assert len(load_test_features(h))==8
try: load_final_test(h,f)
except ValueError: pass
else: raise AssertionError('unfrozen test opened')
e=load_final_test(h,f,frozen=True); assert len(e)==8 and e['y'].sum()==4
assert np.isclose(evaluate_policy(e,e[['loan_id']].assign(p_default=.1),1)['effect_usd'],0)
vr=load_dev_economics(h); assert len(vr)==8 and vr['econ_valid'].sum()==7
pr=vr[['loan_id']].assign(p_default=np.where(vr['y'].eq(0),.1,.9)).sample(frac=1,random_state=42)
rule,tab,res=choose_threshold(vr,pr); assert res['effect_usd']>0
for bad in [pr.iloc[:-1],pd.concat([pr,pr.iloc[[0]]]),pr.assign(p_default=1.1),pr.assign(p_default=np.nan),pr.assign(loan_id=['wrong']+pr.loan_id.iloc[1:].tolist())]:
 try: evaluate_policy(vr,bad,.5)
 except ValueError: pass
 else: raise AssertionError('invalid predictions accepted')
try: choose_threshold(e,e[['loan_id']].assign(p_default=.1))
except ValueError: pass
else: raise AssertionError('test threshold optimized')
with zipfile.ZipFile(out/'handoff_for_sasha.zip') as z:
 assert not any('final_only' in s or 'targets_test' in s or 'finance_test' in s for s in z.namelist()); assert 'handoff/part1_contract.py' in z.namelist()
 assert z.testzip() is None
print('PASS: end-to-end + holdout + shuffled joins + invalid ID/probabilities + threshold + archive', flush=True)

# Regression test for the original error: independently shuffle three separate files.
expected=load_dev_economics(h).set_index('loan_id').sort_index()
for filename in ['targets_dev.csv.gz','splits.csv.gz','economics_dev.csv.gz']:
    path=h/filename
    read_table(path).sample(frac=1,random_state=42).to_csv(path,index=False)
actual=load_dev_economics(h).set_index('loan_id').sort_index()
assert np.array_equal(expected['y'],actual['y'])
assert np.array_equal(expected['split'],actual['split'])
assert np.allclose(expected['profit'],actual['profit'],equal_nan=True)
path=h/'targets_dev.csv.gz'; target=read_table(path)
for broken in [target.iloc[:-1],pd.concat([target,target.iloc[[0]]]),target.assign(y=2)]:
    broken.to_csv(path,index=False)
    try: load_dev_economics(h)
    except ValueError: pass
    else: raise AssertionError('broken targets accepted')
target.to_csv(path,index=False)
print('PASS: independently shuffled economy/target/split files, missing and duplicate targets rejected')
