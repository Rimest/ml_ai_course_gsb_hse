"""Эксперименты на разработке. Метки последних трёх дней не участвуют в обучении."""
from features import *
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from catboost import CatBoostClassifier,CatBoostRanker,Pool
from scipy.sparse import hstack
from threadpoolctl import threadpool_limits
from time import perf_counter
import joblib, warnings
from sklearn.exceptions import ConvergenceWarning

full=basic+sim+hist+['category_id']
def split(d):
    groups=[d.loc[mask].reset_index(drop=True) for mask in (d.day<=12,d.day.between(13,14),d.day>=17)]
    assert sum(map(len,groups))==len(d) and all(len(g)>0 for g in groups)
    return groups
def fit(d,retrain=False):
    tr,ca,va=split(d)
    path=root/'run_v2.joblib'
    if path.exists() and not retrain:
        result=joblib.load(path)
        assert result['key']==pd.util.hash_pandas_object(d).sum()
        return result
    times={}
    scores={}
    models={}
    def save(name,model,t,arrays):
        times[name]=round(perf_counter()-t,2)
        scores[name]=[(model.predict(x) if isinstance(model,CatBoostRanker) else model.predict_proba(x)[:,1]).astype('f') for x in arrays]
        models[name]=model
        print(name,times[name],flush=True)
    for name,cols,depth,it in [('Base',basic+['category_id'],6,100),('Vector',basic+sim+['category_id'],6,100),
            ('History',full,6,100),('Shallow',full,4,100),('Deep',full,8,100),('Long',full,6,220),('Yeti',full,6,65)]:
        opt=dict(iterations=it,depth=depth,learning_rate=.13,random_seed=42,thread_count=6,
                 allow_writing_files=False,verbose=False,cat_features=['category_id'],one_hot_max_size=60)
        t=perf_counter()
        if name=='Yeti':
            model=CatBoostRanker(loss_function='YetiRank:permutations=3',**opt)
            model.fit(tr[cols],tr.target,group_id=tr.feed_id)
        else:
            model=CatBoostClassifier(loss_function='Logloss',**opt).fit(tr[cols],tr.target)
        save(name,model,t,[x[cols] for x in [tr,ca,va]])
    with threadpool_limits(limits=1):
        scaler=StandardScaler().fit(tr[full[:-1]].astype('f'))
        enc=OneHotEncoder(handle_unknown='ignore',dtype='f').fit(tr[['category_id']])
        def design(x):
            return hstack([scaler.transform(x[full[:-1]].astype('f')),enc.transform(x[['category_id']])],format='csr')
        xs=list(map(design,[tr,ca,va]))
        for name,model in [('Logit',LogisticRegression(max_iter=150,random_state=42)),
                ('MLP',MLPClassifier(hidden_layer_sizes=(32,16),batch_size=2048,max_iter=8,random_state=42,tol=0))]:
            t=perf_counter()
            model.fit(xs[0],tr.target)
            save(name,model,t,xs)
    result=dict(key=pd.util.hash_pandas_object(d).sum(),scores=scores,times=times,models=models,scaler=scaler,encoder=enc)
    joblib.dump(result,path)
    return result
if __name__=='__main__':fit(build(),True)
