from policy03 import *
def verify():
    d=Data('replicate')
    w=dict(np.load(dest/'weights03.npz'))
    s=getscore(d,w,'Blend02')
    ref=d.metric(s)
    alt=d.metric(getscore(d,w,'ByHistory'))
    simple=d.metric(getscore(d,w,'List5'))
    ix,ok,X=design(d,s)
    m=CatBoostClassifier().load_model(str(dest/'prefix03.cbm'))
    p3=np.zeros(ok.shape)
    p3[ok]=m.predict_proba(X,thread_count=5)[:,1]
    cfg=json.loads(Path('frozen.json').read_text())
    a,b,c,e=cfg['coefficients'][0]
    L=np.log(d.n)[:,None]
    p2=expit(cfg['intercept'][0]+(a+e*L)*s[ix]+b*L+c*L**2)*ok
    y=d.y[ix]*ok
    rows=[]
    def record(name,k,cost):
        use=np.arange(30)<k[:,None]
        assert not (use&~ok).any()
        hits=(y*use).sum(1)
        value=1000*(hits*100-k*cost)
        rows.append([name,cost,len(k),k.mean(),(k==0).mean(),hits.mean()*1000,value.mean(),1000*((100*d.p/d.n-cost)*k).mean()])
        return value
    tests={'History-Blend':alt[:,0]-ref[:,0],'History-List5':alt[:,0]-simple[:,0],'List5-Blend':simple[:,0]-ref[:,0]}
    daily=[]
    for cost in [2,4,6,8]:
        fixed=record('Fixed12',np.minimum(d.n,12),cost)
        kp2=decision(p2,ok,cost)
        kp3=decision(p3,ok,cost)
        old=record('Prob02',kp2,cost)
        new=record('Prob03',kp3,cost)
        nonzero=record('MinOne',decision(p3,ok,cost,at_least_one=True),cost)
        if cost==4:
            tests.update({'Prob03-Fixed12':new-fixed,'Prob03-Prob02':new-old,'MinOne-Fixed12':nonzero-fixed})
            for day in [17,18,19]:
                q=d.day==day
                daily.append([day,q.sum(),ref[q,0].mean(),alt[q,0].mean(),simple[q,0].mean(),fixed[q].mean(),old[q].mean(),new[q].mean(),kp3[q].mean()])
    pd.DataFrame(daily,columns=['day','feeds','Blend02','ByHistory','List5','fixed','prob02','prob03','places']).to_csv('replicate_days.csv',index=False)
    t=pd.DataFrame(rows,columns=['policy','cost','feeds','places','skip','hits','value','random_same_size'])
    t.to_csv('replicate_costs.csv',index=False)
    print(t.round(3),flush=True)
    ci=interval(d,list(tests.values()))
    c=pd.DataFrame([[name,test.mean(),*bounds] for (name,test),bounds in zip(tests.items(),ci)],columns=['test','delta','low','high'])
    print(c)
    c.to_csv('replicate_ci.csv',index=False)
    print('Candidates',len(d.y))
if __name__=='__main__':
    with threadpool_limits(limits=1):verify()
