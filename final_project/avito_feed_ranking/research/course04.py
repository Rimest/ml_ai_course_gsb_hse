"""Final ensemble interpretation and validation on development data only."""
from decision03 import Selector
from network import fields,block,pilot,combine,asdf,measure,np,pd,root
from math import comb
from pathlib import Path
from sklearn.metrics import roc_auc_score,average_precision_score
groups={'f1–f5':fields[:5],
        'Вектор пользователя':['cos','dot','missing','vec_norm'],
        'Похожесть на историю':['session_cos','last_sim','hist_mean','hist_max','max32','mean32','max_decay','hist_cos_sd','top3','hist_valid','sim_rank','max_gap','mean_gap'],
        'Сравнение с лентой':['in_feed','relative_cos','cos_z','cos_max_gap','cos_rank','cat_cos_gap','cat_best','feed_size']}
groups['Категории и события']=[k for k in fields if not any(k in g for g in groups.values())]
cols=[[fields.index(k) for k in g] for g in groups.values()]
assert sorted(sum(cols,[]))==list(range(48))
def diagnostics(app):
    rows=[]
    for mode in ('train','dev'):
        d=combine(pilot,mode)
        x,y,n=d[:3]
        f=asdf(d)
        s=app.base.score(x,n)[0]
        a=np.r_[0,np.cumsum(n)[:-1]]
        p=np.add.reduceat(y,a)
        nd,h=measure(f,s,12)
        rows.append([mode,len(n),len(y),y.mean(),nd.mean(),h.mean()*1000,h.sum()/p.sum(),np.mean(h/p),np.mean(h/np.minimum(12,n)),roc_auc_score(y,s),average_precision_score(y,s)])
    pd.DataFrame(rows,columns=['split','feeds','pairs','positive_rate','ndcg','hits12','micro_recall','macro_recall','macro_precision','roc_auc','average_precision']).to_csv('diagnostics04.csv',index=False)
    return d
def coalition_values(model,feed,focal,columns):
    """Replace only the focal candidate. Attention must see the original competitors."""
    size,width=feed.shape
    count=1<<len(columns)
    batches=np.broadcast_to(feed,(count,size,size,width)).copy()
    # Each reference supplies the missing groups for one copy of the feed.
    for mask,batch in enumerate(batches):
        hybrid=feed.copy()
        for bit,c in enumerate(columns):
            if mask>>bit&1:
                hybrid[:,c]=feed[focal,c]
        batch[:,focal,:]=hybrid
    scores=model.score(batches.reshape(-1,width),np.full(count*size,size,dtype='i'))[0]
    return scores.reshape(count,size,size)[:,:,focal].mean(axis=1)

def explain(app,d):
    x,y,n=d[:3]
    count=600
    n=n[:count]
    x=x[:sum(n)]
    y=y[:sum(n)]
    a=np.r_[0,np.cumsum(n)[:-1]]
    f=pd.DataFrame({'feed_id':np.repeat(np.arange(len(n)),n),'target':y})
    s,k,ix,_=app.select(x,n)
    orig=measure(f,s)[0].mean()
    rng=np.random.default_rng(42)
    rows=[]
    for name,c in zip(groups,cols):
        vals=[]
        for r in range(5):
            shuffled=x.copy()
            perm=np.concatenate([j+rng.permutation(m) for j,m in zip(a,n)])
            shuffled[:,c]=x[perm][:,c]
            after=app.base.score(shuffled,n)[0]
            vals.append(orig-measure(f,after)[0].mean())
        rows.append([name,orig,np.mean(vals),min(vals),max(vals)])
    pd.DataFrame(rows,columns=['group','base','drop','min','max']).to_csv('importance04.csv',index=False)
    local=[]
    for target in [1,0]:
        j=next(j for j in range(len(n)) if 20<=n[j]<=100 and k[j]>0 and y[a[j]+ix[j][0]]==target)
        feed=x[a[j]:a[j]+n[j]]
        # Interventional group Shapley values. All candidates of this feed are references.
        L=len(cols)
        z=coalition_values(app.base,feed,ix[j][0],cols)
        shap=[]
        for b in range(L):
            shap.append(sum((z[mask|1<<b]-z[mask])/(L*comb(L-1,mask.bit_count())) for mask in range(1<<L) if not mask>>b&1))
        assert np.isclose(z[0]+sum(shap),s[a[j]+ix[j][0]],atol=1e-5)
        local.append([target,int(n[j]),int(k[j]),z[0],z[-1],*shap])
    pd.DataFrame(local,columns=['label','length','K','reference','score',*groups]).to_csv('explain04.csv',index=False)
if __name__=='__main__':
    app=Selector()
    explain(app,diagnostics(app))
    for file in ('diagnostics04.csv','importance04.csv','explain04.csv'):print(Path(file).read_text('utf8'))
