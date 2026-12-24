"""Descriptive checks on val after the frozen comparison. Nothing here selects a model or a rule.
Course techniques: money versus fixed K, hindsight K and ceiling, cost and odds sensitivity,
calibration by deciles, groups of feeds. Writes aggregates only."""
import numpy as np
import pandas as pd
from types import SimpleNamespace
CAP=30
COSTS=(2.,4.,6.,8.)
ODDS=(0.5,0.7,0.85,1.,1.2)
def prefix_hits(y,s,n,cap=CAP):
    """Positives among the first K by score, K=0..cap, ties put positives last as in measure."""
    n=np.asarray(n)
    a=np.r_[0,np.cumsum(n)[:-1]]
    g=np.repeat(np.arange(len(n)),n)
    o=np.lexsort((y,-s,g))
    pos=np.arange(len(y))-a[g]
    keep=pos<cap
    cum=np.zeros((len(n),cap+1))
    np.add.at(cum,(g[keep],pos[keep]+1),y[o][keep])
    cum=np.cumsum(cum,1)
    size=np.minimum(np.arange(cap+1)[None,:],n[:,None])
    return np.take_along_axis(cum,size,1),size
def odds(p,r):
    """Multiply the odds p/(1-p) by r."""
    return r*p/(r*p+1-p)
def best_prefix(gain,ok):
    """Smallest K with the largest cumulative gain over allowed places, zero allowed."""
    c=np.column_stack([np.zeros(len(gain)),np.cumsum(np.where(ok,gain,0.),1)])
    return c.argmax(1)
def money(hits,places,cost,worth=100.):
    return 1000*(worth*hits-cost*places)
def table(d,app,interval):
    x,y,n,f,u,day=d
    n=np.asarray(n)
    a=np.r_[0,np.cumsum(n)[:-1]]
    s,_,full,p=app.select(x,n,cost=0.)
    ok=np.arange(CAP)[None,:]<np.minimum(n,CAP)[:,None]
    label=np.zeros(p.shape)
    for j,idx in enumerate(full):label[j,:len(idx)]=y[a[j]+idx]
    cum,size=prefix_hits(y,s,n)
    positives=np.add.reduceat(y,a)
    rows=[];curve=[]
    for c in COSTS:
        k=best_prefix(100*p-c,ok)
        hits=np.take_along_axis(np.column_stack([np.zeros(len(n)),np.cumsum(label,1)]),k[:,None],1)[:,0]
        pred=(p*(np.arange(CAP)[None,:]<k[:,None])).sum(1)
        prob=money(hits,k,c)
        fixed=money(cum,size,c)
        kbest=int(fixed.mean(0).argmax())
        hind=best_prefix(100*label-c,ok)
        hindsight=money(np.take_along_axis(np.column_stack([np.zeros(len(n)),np.cumsum(label,1)]),hind[:,None],1)[:,0],hind,c)
        ceiling=money(np.minimum(positives,np.minimum(n,CAP)),np.minimum(positives,np.minimum(n,CAP)),c)
        ci=interval(SimpleNamespace(u=u,num=len(n)),[prob-fixed[:,12],prob-fixed[:,kbest]])
        rows.append(dict(cost=c,places=k.mean(),skip=(k==0).mean(),hits=1000*hits.mean(),predicted=1000*pred.mean(),
            prob03=prob.mean(),blend12=fixed[:,12].mean(),best_fixed_K=kbest,best_fixed=fixed[:,kbest].mean(),
            hindsight_K=hindsight.mean(),ceiling=ceiling.mean(),
            vs_blend12=(prob-fixed[:,12]).mean(),vs_blend12_low=ci[0][0],vs_blend12_high=ci[0][1],
            vs_best_fixed=(prob-fixed[:,kbest]).mean(),vs_best_fixed_low=ci[1][0],vs_best_fixed_high=ci[1][1]))
        curve+= [dict(cost=c,K=K,rub_1000=v) for K,v in enumerate(fixed.mean(0))]
    odd=[]
    for r in ODDS:
        k=best_prefix(100*odds(p,r)-4,ok)
        hits=np.take_along_axis(np.column_stack([np.zeros(len(n)),np.cumsum(label,1)]),k[:,None],1)[:,0]
        odd.append(dict(odds_multiplier=r,places=k.mean(),skip=(k==0).mean(),hits=1000*hits.mean(),rub_1000=money(hits,k,4.).mean()))
    m=ok.ravel()
    pp,yy=p.ravel()[m],label.ravel()[m]
    dec=pd.qcut(pp,10,labels=False,duplicates='drop')
    cal=pd.DataFrame({'decile':dec+1,'predicted':pp,'actual':yy}).groupby('decile').agg(pairs=('actual','size'),predicted=('predicted','mean'),actual=('actual','mean')).reset_index()
    rank=pd.DataFrame({'place':np.tile(np.arange(1,CAP+1),len(n))[m],'predicted':pp,'actual':yy}).groupby('place').agg(pairs=('actual','size'),predicted=('predicted','mean'),actual=('actual','mean')).reset_index()
    k4=best_prefix(100*p-4,ok)
    hits4=np.take_along_axis(np.column_stack([np.zeros(len(n)),np.cumsum(label,1)]),k4[:,None],1)[:,0]
    pred4=(p*(np.arange(CAP)[None,:]<k4[:,None])).sum(1)
    hist=x[a,app_fields().index('hist_len')].astype(float)
    frame=pd.DataFrame(dict(length=pd.cut(n,[4,20,50,100,301],labels=['5–20','21–50','51–100','101–301']).astype(str),
        history=pd.cut(hist,[-1,0,10,50,100,np.inf],labels=['0','1–10','11–50','51–100','>100']).astype(str),
        day=day.astype(str),positives=positives,K=k4,hits=hits4,predicted=pred4,prob03=money(hits4,k4,4.),blend12=money(cum[:,12],size[:,12],4.)))
    seg=[]
    for key in ['length','history','day']:
        t=frame.groupby(key).agg(feeds=('K','size'),positives=('positives','mean'),K=('K','mean'),hits=('hits','mean'),
            predicted=('predicted','mean'),prob03=('prob03','mean'),blend12=('blend12','mean')).reset_index().rename(columns={key:'group'})
        t.insert(0,'by',key)
        seg.append(t)
    return pd.DataFrame(rows),pd.DataFrame(curve),pd.DataFrame(odd),cal,rank,pd.concat(seg,ignore_index=True)
def app_fields():
    from wide import fields
    return fields
if __name__=='__main__':
    from final04 import holdout,Selector,interval
    from network import measure,asdf
    d=holdout()
    app=Selector()
    cost,curve,odd,cal,rank,seg=table(d,app,interval)
    n=d[2];a=np.r_[0,np.cumsum(n)[:-1]]
    s=app.select(d[0],n)[0]
    z=measure(asdf(d),s,5)[0]
    r=measure(asdf(d),None,5)[0]
    hist=d[0][a,app_fields().index('hist_len')].astype(float)
    nd=pd.DataFrame(dict(length=pd.cut(n,[4,20,50,100,301],labels=['5–20','21–50','51–100','101–301']).astype(str),
        history=pd.cut(hist,[-1,0,10,50,100,np.inf],labels=['0','1–10','11–50','51–100','>100']).astype(str),day=d[5].astype(str),ndcg=z,random=r))
    extra=pd.concat([nd.groupby(k)[['ndcg','random']].mean().reset_index().rename(columns={k:'group'}).assign(by=k) for k in ['length','history','day']],ignore_index=True)
    seg=seg.merge(extra,on=['by','group'])
    order={'length':['5–20','21–50','51–100','101–301'],'history':['0','1–10','11–50','51–100','>100'],'day':['22','23','24','25']}
    seg=seg.assign(o=[list(order).index(b)*100+order[b].index(g) for b,g in zip(seg.by,seg.group)]).sort_values('o').drop(columns='o')
    for name,t in [('cost05',cost),('fixed_k05',curve),('odds05',odd),('calibration05',cal),('place05',rank),('segments05',seg)]:
        t.to_csv(name+'.csv',index=False)
        print(name);print(t.round(4).to_string(index=False))
