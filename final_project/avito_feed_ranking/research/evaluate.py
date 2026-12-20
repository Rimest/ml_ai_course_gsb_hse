from models import *
from scipy.special import logit
from sklearn.metrics import log_loss,brier_score_loss
def layout(x):
    ids=x.feed_id.to_numpy()
    a=np.flatnonzero(np.r_[True,ids[1:]!=ids[:-1]])
    assert len(a)==x.feed_id.nunique()
    n=np.diff(np.r_[a,len(ids)])
    y=x.target.to_numpy().astype(int)
    p=np.add.reduceat(y,a)
    assert p.min()>0
    return a,n,y,p

def measure(x,s=None,k=5):
    a,n,y,p=layout(x)
    w=1/np.log2(2+np.arange(max(n)))
    ideal=np.cumsum(w)[p-1]
    if s is None:
        return np.cumsum(w)[n-1]*p/n/ideal, np.minimum(k,n)*p/n
    assert len(s)==len(x) and np.isfinite(s).all()
    # При равенстве оценок хуже для модели, как в calculate_metrics.py.
    order=np.lexsort((y,-s,np.repeat(np.arange(len(n)),n)))
    j=np.arange(len(y))-np.repeat(a,n)
    return np.add.reduceat(y[order]*w[j],a)/ideal,np.add.reduceat(y[order]*(j<k),a)

def compare(tr,va,r):
    table=[]
    rng=np.random.default_rng(42)
    variants={'Random':(None,None),'Category':tuple(x.share.to_numpy(dtype=float)+rng.random(len(x))*1e-10 for x in (tr,va))}
    variants.update({k:(v[0],v[2]) for k,v in r['scores'].items()})
    byfeed={}
    for name,(u,v) in variants.items():
        z,h=measure(va,v)
        byfeed[name]=z
        table.append([name,measure(tr,u)[0].mean(),z.mean(),1000*h.mean(),r['times'].get(name,0)])
    return pd.DataFrame(table,columns=['Модель','NDCG train','NDCG dev','Метки@5/1000','Обучение, с']).set_index('Модель'),pd.DataFrame(byfeed)

def interval(va,diff):
    a=layout(va)[0]
    user=va.user_id.to_numpy()[a].astype('int64')
    user=np.where(user==0,-1-np.arange(len(a)),user)
    _,g=np.unique(user,return_inverse=True)
    total=np.bincount(g,weights=diff)
    count=np.bincount(g)
    rng=np.random.default_rng(42)
    means=[]
    for _ in range(20):
        idx=rng.integers(len(count),size=(100,len(count)))
        means.extend(total[idx].sum(1)/count[idx].sum(1))
    return np.quantile(means,[.025,.975])

def calibration(ca,va,arr,rank=False):
    def link(s):
        return s if rank else logit(s.clip(1e-7,1-1e-7))
    m=LogisticRegression(C=1000).fit(link(arr[1])[:,None],ca.target)
    assert m.coef_[0,0]>0
    prob=m.predict_proba(link(arr[2])[:,None])[:,1]
    print('Доля меток, средний прогноз, Logloss, Brier')
    for s in ([prob] if rank else [arr[2],prob]):
        print(np.round([va.target.mean(),s.mean(),log_loss(va.target,s.astype(float)),brier_score_loss(va.target,s)],6))
    return prob

def economics(va,s):
    a,n,y,p=layout(va)
    # Отдельная случайная жеребьёвка равных оценок без обращения к меткам.
    order=np.lexsort((np.random.default_rng(42).random(len(y)),-s,np.repeat(np.arange(len(n)),n)))
    j=np.arange(len(y))-np.repeat(a,n)
    rows=[]
    for k in range(31):
        top=(j<k)
        m=np.minimum(k,n)
        actual=np.add.reduceat(y[order]*top,a)
        expected=np.add.reduceat(s[order]*top,a)
        rows.append([k,1000*m.mean(),1000*expected.mean(),1000*actual.mean(),1000*(p*m/n).mean()])
    q=pd.DataFrame(rows,columns=['K','slots','pred','hits','random']).set_index('K')
    for cost in [2,4,6,8]:
        q[f'C={cost}']=100*q.hits-cost*q.slots
    return q
if __name__=='__main__':
    d=build()
    tr,ca,va=split(d)
    r=fit(d)
    tab,b=compare(tr,va,r)
    tab.to_csv('comparison.csv',encoding='utf-8-sig')
    print(tab)
    best=tab['NDCG dev'].idxmax()
    print(best,interval(va,b[best]-b.Vector))
    print(economics(va,calibration(ca,va,r['scores'][best],best=='Yeti')).round(1).to_string())
