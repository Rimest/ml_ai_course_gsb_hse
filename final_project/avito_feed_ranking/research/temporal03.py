"""03. Feed-level stacking, horizontal and temporal splits, decision rules."""
from pathlib import Path
import numpy as np,pandas as pd,os,json,sys
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from wide import order,root
dest=root/'windows'
labels=['Forest','Attention','Query','SmallAtt','MLP']+[f'D{a}-{b}' for a,b in [(6,7),(8,9),(10,12),(11,12),(6,12)]]
class Data:
    def __init__(self,stage):
        seq={'cal':order[112:144],'search':order[160:192],'confirm':order[200:328],'replicate':order[336:400]}[stage]
        cols={}
        for j,i in enumerate(seq):
            with np.load(dest/f'{stage}{j:03}.npz') as q:
                assert np.all(q['part']==i)
                for k in q.files:cols.setdefault(k,[]).append(q[k])
        for k in list(cols):setattr(self,k,np.concatenate(cols.pop(k)))
        self.n=self.n.astype(int)
        self.a=np.r_[0,np.cumsum(self.n)[:-1]]
        self.g=np.repeat(np.arange(len(self.n),dtype='i'),self.n)
        self.p=np.add.reduceat(self.y,self.a).astype(int)
        assert np.all(self.p>0) and len(np.unique(self.f))==len(self.n) and self.n.sum()==len(self.y)
        self.bin=np.digitize(self.n,[21,51,101])
        self.hbin=np.digitize(self.hist,[51,256])
        self.log=np.log(self.n)[self.g]
        self.num=len(self.n)
        self.pos=np.arange(len(self.y))-self.a[self.g]
        self.disc=1/np.log2(2+np.arange(max(self.n)))
        self.idcg=np.cumsum(self.disc)[self.p-1]
    def sums(self,v):return np.add.reduceat(v,self.a)
    def metric(self,s):
        ix=np.lexsort((self.y,-s,self.g))
        z=self.y[ix]
        return np.stack([self.sums(z*self.disc[self.pos])/self.idcg,self.sums(z*(self.pos<5))*1000,self.sums(z*(self.pos<12))*1000],1)
def soft_fit(X,n,y,penalty=25):
    a=np.r_[0,np.cumsum(n)[:-1]]
    g=np.repeat(np.arange(len(n),dtype='i'),n)
    truth=y/np.add.reduceat(y,a)[g]
    def obj(w):
        s=X@w
        mx=np.maximum.reduceat(s,a)
        prob=np.exp(s-mx[g])
        denom=np.add.reduceat(prob,a)
        return (np.log(denom)+mx).sum()-truth@s+penalty*w@w, X.T@(prob/denom[g]-truth)+2*penalty*w
    r=minimize(obj,np.full(X.shape[1],.1),jac=True,bounds=[(0,None)]*X.shape[1],method='L-BFGS-B',options={'ftol':1e-10,'maxiter':120})
    assert r.success,r.message
    return r.x
def fit(d):
    mu,sd=d.raw.mean(0),d.raw.std(0)
    X=(d.raw-mu)/sd
    weights={'global':soft_fit(X,d.n,d.y),'base':soft_fit(X[:,:5].copy(),d.n,d.y)}
    for key,v in [('len',d.bin),('history',d.hbin),('day',d.day)]:
        for i in np.unique(v):
            f=v==i
            take=f[d.g]
            weights[key+str(i)]=soft_fit(X[take],d.n[f],d.y[take])
    pd.DataFrame.from_dict({k:np.pad(v,(0,len(labels)-len(v))) for k,v in weights.items()},orient='index',columns=labels).to_csv('window_weights.csv')
    np.savez(dest/'weights03.npz',mu=mu,sd=sd,**weights)
    return dict(mu=mu,sd=sd,**weights)
def variants(d,w,only=None):
    X=(d.raw-w['mu'])/w['sd']
    ref=pd.read_csv('weights.csv')
    old=(d.raw[:,:5]-ref['mean'].to_numpy())/ref['std'].to_numpy()@ref.coef.to_numpy()
    yield 'Blend02',old
    if only=='Blend02':return
    for i,k in enumerate(labels):
        if only is None or k==only:yield k,X[:,i]
    yield 'Equal5',X[:,:5].mean(1)
    yield 'Equal10',X.mean(1)
    yield 'WindowMean',X[:,[5,6,7]].mean(1)
    yield 'RecentMix',X[:,[5,6,7]]@np.array([.15,.25,.6])
    yield 'Half',X[:,[0,4]].mean(1)
    yield 'List5',X[:,:5]@w['base']
    yield 'List10',X@w['global']
    yield 'LateWeights',X@w['day14']
    yield 'EarlyWeights',X@w['day13']
    for key,v in [('len',d.bin),('history',d.hbin)]:
        scores=np.zeros(len(d.y))
        for i in np.unique(v):
            rows=(v==i)[d.g]
            scores[rows]=X[rows]@w[key+str(i)]
        yield 'ByLength' if key=='len' else 'ByHistory',scores
    if only is None or only=='RankMean':
        ranks=np.zeros(len(d.y))
        for j in range(5):
            ranks+=pd.Series(X[:,j]).groupby(d.g,sort=False).rank(method='average').to_numpy()
        # Resolve aggregate ties by the equal mean, never by the original position.
        yield 'RankMean',ranks+1e-6*X[:,:5].mean(1)
def getscore(d,w,key):
    return next(s for k,s in variants(d,w,key) if k==key)
def evaluate(d,w):
    table=[]
    for name,s in variants(d,w):
        z=d.metric(s)
        a,b,c=z.mean(0)
        table.append([name,a,b,c,*[z[d.day==i,0].mean() for i in (17,18)]])
        print(name,round(a,6),round(c,2),flush=True)
    t=pd.DataFrame(table,columns=['name','ndcg','hits5','hits12','day17','day18']).set_index('name').sort_values('ndcg',ascending=False)
    t.to_csv('window_search.csv')
    return t
def top(d,s):
    ix=np.lexsort((np.random.default_rng(42).random(len(s)),-s,d.g))
    out=np.full((d.num,30),-1)
    use=d.pos<30
    out[d.g[use],d.pos[use]]=ix[use]
    return out, out>=0
def policy_fit(d,s):
    ix,ok=top(d,s)
    vals=d.y[ix]*ok
    gains=np.column_stack([np.zeros(d.num),np.cumsum(100*vals-4*ok,axis=1)])
    k=int(gains.mean(0).argmax())
    by=[int(gains[d.bin==i].mean(0).argmax()) for i in range(4)]
    return k,by
def run():
    d=Data('cal')
    w=fit(d)
    del d
    v=Data('search')
    t=evaluate(v,w)
    key=t.index[0]
    k,by=policy_fit(v,getscore(v,w,key))
    plan=dict(winner=key,fixed=k,by_length=by,reference='Blend02',referenceK=12,day=19,blocks=order[200:328])
    Path('chosen03.json').write_text(json.dumps(plan))
    print(key,k,by)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
