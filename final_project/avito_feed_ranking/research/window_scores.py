"""Only build the confirmation data after choices are recorded."""
from windows_gpu import *
from scorecard import predictor
names=['forest32:5120','splineAtt512','wide16_7:180','splineAtt128','plain512']
labels=['Forest','Attention','Query','SmallAtt','MLP']+[f'D{a}-{b}' for a,b in windows]
sets={'cal':(order[112:144],[13,14]),'search':(order[160:192],[17,18]),'confirm':(order[200:328],[19])}
sets['replicate']=(order[336:400],[17,18,19])
assert not (set(chain.from_iterable(x[0] for x in sets.values()))&set(pilot+audit+order[80:92]))
assert len(set(chain.from_iterable(x[0] for x in sets.values())))==sum(len(x[0]) for x in sets.values())
def collect(stage):
    if stage=='confirm':assert Path('chosen03.json').exists()
    seq,days=sets[stage]
    fun=[predictor(k) for k in names]
    mods=[CatBoostRanker().load_model(str(dest/f'window_{a}_{b}.cbm')) for a,b in windows]
    t=time.time()
    for j,i in enumerate(seq):
        path=dest/f'{stage}{j:03}.npz'
        if path.exists():continue
        x,y,n,f,u,day=subset(i,days)
        a=np.r_[0,np.cumsum(n)[:-1]]
        safe=(x,np.zeros_like(y),n)
        score=[m(safe) for m in fun]
        d=matrix(x)
        score.extend(m.predict(d,thread_count=6) for m in mods)
        raw=np.column_stack(score)
        assert np.isfinite(raw).all() and len(x)==n.sum()
        np.savez(path,raw=raw,y=y,n=n,f=f,u=u,day=day,hist=d.hist_len.to_numpy()[a],part=np.full(len(n),i))
        if (j+1)%8==0:print(stage,j+1,round(time.time()-t),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:collect(s)
