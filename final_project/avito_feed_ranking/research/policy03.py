from temporal03 import *
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss
import gc
edges=['5–20','21–50','51–100','101–301']
def design(d,s):
    ix,ok=top(d,s)
    score=s[ix]
    mean=d.sums(s)/d.n
    var=np.maximum(d.sums(s*s)/d.n-mean**2,0)
    feat=np.stack(np.broadcast_arrays(score,np.arange(30)[None,:]+1,d.n[:,None],d.hist[:,None],score-mean[:,None],score[:,:1]-score,np.sqrt(var)[:,None]),axis=2)
    return ix,ok,feat[ok]
def model_fit(d,s):
    ix,ok,X=design(d,s)
    m=CatBoostClassifier(iterations=140,depth=5,learning_rate=.08,l2_leaf_reg=12,random_seed=42,thread_count=5,verbose=False,allow_writing_files=False)
    m.fit(X,d.y[ix[ok]])
    m.save_model(str(dest/'prefix03.cbm'))
    return m
def decision(p,ok,cost=4,at_least_one=False):
    gains=np.cumsum((100*p-cost)*ok,1)
    if at_least_one:return 1+gains.argmax(1)
    return np.column_stack([np.zeros(len(p)),gains]).argmax(1)
def tune(d,w):
    s=getscore(d,w,'Blend02')
    k,by=policy_fit(d,s)
    rand=d.p/d.n
    vals=np.maximum(0,np.minimum(np.arange(31)[None,:],d.n[:,None]))*(100*rand[:,None]-4)
    randby=[int(vals[d.bin==i].mean(0).argmax()) for i in range(4)]
    m=model_fit(d,s)
    pars=dict(fixed=k,groups=by,random_groups=randby)
    Path('prefix03.json').write_text(json.dumps(pars))
    print('Policy',pars,flush=True)
    return m,pars
def interval(d,arr):
    ids=d.u.astype('int64')
    ids=np.where(ids==0,-1-np.arange(len(ids)),ids)
    _,g=np.unique(ids,return_inverse=True)
    sums=np.stack([np.bincount(g,weights=x) for x in arr]+[np.bincount(g)],1)
    rng=np.random.default_rng(42)
    dist=[]
    for _ in range(100):
        z=sums[rng.integers(len(sums),size=(20,len(sums)))].sum(1)
        dist.extend(z[:,:-1]/z[:,[-1]])
    return np.quantile(dist,[.025,.975],axis=0).T
def trial(d,w,m,pars):
    plan=json.loads(Path('chosen03.json').read_text())
    assert plan['blocks']==order[200:328] and np.all(d.day==19)
    z={}
    keep=['Blend02',plan['winner'],'WindowMean','D6-12','D11-12','RecentMix','Equal5','List5','ByLength','Half','RankMean']
    for name,s in variants(d,w):
        if name in keep:z[name]=d.metric(s)
    ref=z['Blend02']
    scores=pd.DataFrame({name:metric.mean(0) for name,metric in z.items()},index=['ndcg','hits5','hits12']).T
    scores.to_csv('check03.csv')
    print(scores,flush=True)
    diff=z[plan['winner']]-ref
    pair=interval(d,list(diff.T))
    pd.DataFrame(np.column_stack([diff.mean(0),pair]),columns=['difference','low','high'],index=scores.columns).to_csv('check03_ci.csv')
    s=getscore(d,w,'Blend02')
    ix,ok,X=design(d,s)
    cfg=json.loads(Path('frozen.json').read_text())
    a,b,c,e=cfg['coefficients'][0]
    L=np.log(d.n)[:,None]
    p1=expit(cfg['intercept'][0]+(a+e*L)*s[ix]+b*L+c*L**2)*ok
    p2=np.zeros_like(p1)
    p2[ok]=m.predict_proba(X,thread_count=5)[:,1]
    obs=d.y[ix]*ok
    r=d.p/d.n
    fixed=np.minimum(d.n,12)
    policies={'Fixed12':fixed,'Intervals':np.minimum(d.n,np.array(plan['by_length'])[d.bin]),
              'Intervals02':np.minimum(d.n,np.array(pars['groups'])[d.bin]),
              'Prob02':decision(p1,ok),'Prob03':decision(p2,ok)}
    byrand=np.minimum(d.n,np.array(pars['random_groups'])[d.bin])
    rows=[];gains={};groups=[];sens=[]
    for name,k in policies.items():
        use=np.arange(30)<k[:,None]
        assert not np.any(use&~ok)
        hits=(obs*use).sum(1)
        value=1000*(100*hits-4*k)
        gains[name]=value
        rows.append([name,k.mean(),np.mean(k==0),1000*hits.mean(),1000*(use*p1).sum(1).mean(),1000*(use*p2).sum(1).mean(),value.mean(),1000*((100*r-4)*k).mean()])
        for i in range(4):
            q=d.bin==i
            groups.append([name,edges[i],q.sum(),k[q].mean(),hits[q].mean()*1000,value[q].mean()])
        for cost in [2,4,6,8]:
            sens.append([name,cost,1000*(100*hits-cost*k).mean()])
    gains['RandomByLength']=1000*((100*r-4)*byrand)
    rows.append(['RandomByLength',byrand.mean(),np.mean(byrand==0),1000*(r*byrand).mean(),np.nan,np.nan,gains['RandomByLength'].mean(),gains['RandomByLength'].mean()])
    out=pd.DataFrame(rows,columns=['policy','places','skip','hits','pred02','pred03','value','random_same_size']).set_index('policy')
    print(out.round(3).to_string(),flush=True)
    out.to_csv('policy03.csv')
    pd.DataFrame(groups,columns=['policy','length','feeds','places','hits','value']).to_csv('policy03_groups.csv',index=False)
    pd.DataFrame(sens,columns=['policy','cost','value']).to_csv('policy03_sensitivity.csv',index=False)
    deltas={k:v-gains['Fixed12'] for k,v in gains.items() if k!='Fixed12'}
    deltas['Prob03 - Intervals']=gains['Prob03']-gains['Intervals']
    ci=interval(d,list(deltas.values()))
    pd.DataFrame([[name,val.mean(),*bounds] for (name,val),bounds in zip(deltas.items(),ci)],columns=['policy','delta','low','high']).to_csv('policy03_ci.csv',index=False)
    # Segment diagnostics and user-cluster sensitivity for unknown user IDs.
    preferred=z[plan['winner']]
    summary=[]
    for key,v in [('length',d.bin),('history',d.hbin),('anonymous',d.u==0)]:
        for i in np.unique(v):
            q=v==i
            summary.append([key,i,q.sum(),ref[q,0].mean(),preferred[q,0].mean(),(gains['Intervals']-gains['Fixed12'])[q].mean()])
    pd.DataFrame(summary,columns=['group','bin','feeds','old','new','gain']).to_csv('segments03.csv',index=False)
    check=dict(feeds=d.num,rows=len(s),positives=int(d.p.sum()),unknown=int((d.u==0).sum()),logloss02=log_loss(obs[ok],p1[ok]),logloss03=log_loss(obs[ok],p2[ok]))
    Path('diagnostics03.json').write_text(json.dumps(check))
    print(check,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        weights=dict(np.load(dest/'weights03.npz'))
        m,pars=tune(Data('search'),weights)
        gc.collect()
        if 'fit' not in sys.argv:trial(Data('confirm'),weights,m,pars)
