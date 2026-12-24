"""One feed or a batch of entire feeds. No target, user ID, original position or time is required."""
from frozen_ranker import FrozenRanker
from windows_gpu import dest
from wide import fields,np,pd,Path,root
from catboost import CatBoostClassifier
from policy03 import design,decision
from types import SimpleNamespace
class Selector:
    def __init__(self):
        self.base=FrozenRanker()
        self.value_model=CatBoostClassifier().load_model(str(dest/'prefix03.cbm'))
    def select(self,x,n,cost=4.,worth=100.,at_least_one=False):
        if worth<=0 or cost<0:raise ValueError('Invalid value scenario')
        n=np.asarray(n,dtype='i')
        if not len(n) or n.min()<5 or n.max()>301 or n.sum()!=len(x):
            raise ValueError('Pass full feeds of size 5 to 301')
        scores,_=self.base.score(x,n)
        a=np.r_[0,np.cumsum(n)[:-1]]
        obj=SimpleNamespace(n=n,num=len(n),a=a,g=np.repeat(np.arange(len(n)),n),
            hist=x[a,fields.index('hist_len')],sums=lambda v: np.add.reduceat(v,a))
        obj.pos=np.arange(len(x))-a[obj.g]
        ix,ok,X=design(obj,scores)
        p=np.zeros_like(ix,dtype='d')
        p[ok]=self.value_model.predict_proba(X,thread_count=4)[:,1]
        k=decision(p,ok,100*cost/worth,at_least_one=at_least_one)
        return scores,k,[row[:length]-start for row,length,start in zip(ix,k,a)],p
if __name__=='__main__':
    from windows_gpu import subset,order
    x,y,n,*_=subset(order[200],[19])
    app=Selector()
    s,k,ix,p=app.select(x,n)
    raw=np.load(dest/'confirm000.npz')['raw']
    weights=pd.read_csv(Path(__file__).parent/'weights.csv')
    old=(raw[:,:5]-weights['mean'].to_numpy())/weights['std'].to_numpy()@weights.coef.to_numpy()
    np.testing.assert_allclose(s,old,atol=1e-8)
    assert all(len(set(ids))==size and np.all(ids>=0) and np.all(ids<m) for ids,size,m in zip(ix,k,n))
    for j in range(len(n)):
        objective=[100*sum(p[j,:l])-4*l for l in range(min(n[j],30)+1)]
        assert int(np.argmax(objective))==k[j]
    print('Checked prefix choices',len(n),'candidates',len(x))
