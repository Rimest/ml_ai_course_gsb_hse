from evaluate import *
from catboost.utils import eval_metric
def verify(d,r):
    tr,ca,v=split(d)
    a,n,y,p=layout(v)
    assert not d.duplicated(['feed_id','item_id']).any()
    assert d.groupby('feed_id').day.nunique().max()==1
    assert not set(['pos','target','user_id','timestamp','item_id','feed_id']) & set(full)
    for name,q in r['scores'].items():
        s=q[-1]
        z=measure(v,s)[0].mean()
        cb=eval_metric(y.tolist(),s.tolist(),'NDCG:type=Base',group_id=np.repeat(np.arange(len(a)),n).tolist(),thread_count=4)[0]
        assert abs(z-cb)<1e-8,(name,z,cb)
    assert np.allclose(measure(v,y.astype(float))[0],1)
    assert np.allclose(measure(v,None)[1],p*5/n)
    print('Проверено моделей',len(r['scores']),'• NDCG совпадает с CatBoost • идеальный порядок даёт 1')
def calibrate2(ca,v,scores):
    def design(x,s):
        a,n,y,p=layout(x)
        length=np.log(np.repeat(n,n))
        return np.column_stack([s,length,length**2,s*length])
    m=LogisticRegression(C=100,max_iter=500).fit(design(ca,scores[1]),ca.target)
    out=m.predict_proba(design(v,scores[2]))[:,1]
    assert np.all(m.coef_[0,0]+m.coef_[0,3]*np.log(layout(v)[1])>0)
    return out
def more(d,r,retrain=False):
    tr,ca,v=split(d)
    path=root/'extra_v1.joblib'
    if path.exists() and not retrain:
        e=joblib.load(path)
        assert e['key']==r['key']
    else:
        e={'key':r['key'],'models':{},'scores':{},'times':{}}
        for name,cols in [('Context',basic+sim+['in_feed','relative_cos','category_id']),
                          ('Recent',basic+sim+['in_feed','relative_cos','share','recent','last10','hist_len','category_id'])]:
            t=perf_counter()
            m=CatBoostClassifier(iterations=100,depth=6,learning_rate=.13,random_seed=42,thread_count=6,
                    allow_writing_files=False,verbose=False,cat_features=['category_id'],one_hot_max_size=60).fit(tr[cols],tr.target)
            e['times'][name]=round(perf_counter()-t,2)
            e['models'][name]=m
            e['scores'][name]=[m.predict_proba(x[cols])[:,1].astype('f') for x in (tr,ca,v)]
        with threadpool_limits(limits=1):
            xs=[hstack([r['scaler'].transform(x[full[:-1]].astype('f')),r['encoder'].transform(x[['category_id']])],format='csr') for x in (tr,ca,v)]
            t=perf_counter()
            m=MLPClassifier(hidden_layer_sizes=(32,16),batch_size=2048,max_iter=24,random_state=42,tol=0).fit(xs[0],tr.target)
            e['times']['MLP24']=round(perf_counter()-t,2)
            e['models']['MLP24']=m
            e['scores']['MLP24']=[m.predict_proba(x)[:,1].astype('f') for x in xs]
        joblib.dump(e,path)
    for k in ['models','scores','times']:r[k].update(e[k])
    return r
if __name__=='__main__':
    d=build()
    r=more(d,fit(d))
    verify(d,r)
    tr,ca,v=split(d)
    t,b=compare(tr,v,r)
    print(t)
    for i,j in [('History','Vector'),('History','Recent'),('Recent','Context'),('Yeti','Shallow')]:
        print(i,j,interval(v,b[i]-b[j]))
    q=calibrate2(ca,v,r['scores']['Yeti'])
    print(economics(v,q).round(1).to_string())
