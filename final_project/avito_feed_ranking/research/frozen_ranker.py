"""Apply the frozen nonzero predictors using only features and group sizes."""
from scorecard import predictor, fields, pd, np, expit, json, Path, root, audit, block, time
directory=Path(__file__).parent
class FrozenRanker:
    def __init__(self):
        w=pd.read_csv(directory/'weights.csv')
        self.active=[(predictor(k),mu,sd,b) for k,mu,sd,b in w.values if b!=0]
        self.cfg=json.loads((directory/'frozen.json').read_text())
    def score(self,x,n):
        n=np.asarray(n)
        assert np.all(n>=1) and n.sum()==len(x) and x.shape[1]==len(fields)
        assert np.isfinite(x).all()
        # The frozen model API needs no observed action, identifier or original position.
        data=(x,np.zeros(len(x),dtype='b'),n)
        s=sum(b*(fn(data).astype(float)-mu)/sd for fn,mu,sd,b in self.active)
        length=np.log(np.repeat(n,n))
        a,b,c,d=self.cfg['coefficients'][0]
        assert np.min(a+d*length)>0
        return s,expit(self.cfg['intercept'][0]+(a+d*length)*s+b*length+c*length**2)
if __name__=='__main__':
    m=FrozenRanker()
    with np.load(root/'audit_private.npz') as z:
        old=z['score']
        oldp=z['prob']
    start=0
    worst=0
    for i in audit:
        x,_,n,*rest=block(i,'dev')
        s,p=m.score(x,n)
        end=start+len(s)
        worst=max(worst,np.max(abs(s-old[start:end])),np.max(abs(p-oldp[start:end])))
        start=end
    assert start==len(old) and worst<1e-8
    print(len(m.active),start,worst)
