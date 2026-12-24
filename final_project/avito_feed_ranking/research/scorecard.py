"""Confirm frozen candidates on unseen late train feeds. Does not read official val."""
from network import *
from evaluate import layout,economics
from catboost import CatBoost
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss,brier_score_loss
from scipy.special import expit
from scipy.optimize import minimize
import hashlib
def predictor(name):
    if ':' in name:
        fn,end=name.split(':')
        m=CatBoost().load_model(str(folder/(fn+'.cbm')))
        def apply(d):
            df=pd.DataFrame(d[0].astype('f'),columns=fields)
            df['category_id']=df.category_id.astype('int32')
            if fn.startswith('pilot'):df['dot']*=10000
            return m.predict(df[m.feature_names_],ntree_end=int(end),thread_count=5,prediction_type='RawFormulaVal')
    else:
        cfg=torch.load(folder/(name+'.pt'),map_location='cpu',weights_only=True)
        w=cfg['model']
        m=Model(w['mean'],w['sd'],cfg['width'],cfg['depth'],'knots' in w)
        m.load_state_dict(w)
        m.to(DEVICE)
        def apply(d):return predict(m,d)
    return apply
def batch_predict(parts,mode,names,extra=False):
    pred=[predictor(n) for n in names]
    scores=[]
    frames=[]
    if extra:
        import joblib
        from models import full
        from scipy.sparse import hstack
        old=joblib.load(root/'run_v2.joblib')
        rng=np.random.default_rng(42)
    for j,i in enumerate(parts):
        d=block(i,mode)
        frames.append(asdf(d))
        raw=[p(d) for p in pred]
        if extra:
            df=pd.DataFrame(d[0].astype('f'),columns=fields)
            df['category_id']=df.category_id.astype('int32')
            df['dot']*=10000
            x=hstack([old['scaler'].transform(df[full[:-1]].astype('f')),old['encoder'].transform(df[['category_id']])],format='csr')
            raw.extend([df.share.values+rng.random(len(df))*1e-10,old['models']['Logit'].decision_function(x),
                        old['models']['Yeti'].predict(df[full],thread_count=5)])
        scores.append(np.column_stack(raw))
        if j%5==4:print(mode,j+1,flush=True)
    return pd.concat(frames,ignore_index=True),np.vstack(scores).astype(float)
def calibrate(v,s):
    a,n,y,p=layout(v)
    length=np.log(np.repeat(n,n))
    return np.column_stack([s,length,length**2,s*length])
def fit_blend(ca,s):
    # Nonnegative slope on each score. Length effects common to a feed cancel in ranking.
    n=s.shape[1]
    sizes=layout(ca)[1]
    length=np.log(np.repeat(sizes,sizes))
    L=np.column_stack([s,length,length**2])
    L=np.ascontiguousarray(np.column_stack([np.ones(len(s)),L]))
    y=ca.target.to_numpy().astype('d')
    def fun(b):
        z=L@b
        return np.logaddexp(0,z).sum()-z@y+5*b[1:1+n]@b[1:1+n],L.T@(expit(z)-y)+np.r_[0,10*b[1:1+n],0,0]
    start=np.zeros(n+3)
    start[0]=-3
    est=minimize(fun,start,jac=True,bounds=[(None,None)]+[(0,None)]*n+[(None,None)]*2,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-12})
    assert est.success,est.message
    return est.x
def bootstrap(v,arr):
    ids=v.user_id.to_numpy()[layout(v)[0]].astype('int64')
    ids=np.where(ids==0,-1-np.arange(len(ids)),ids)
    _,g=np.unique(ids,return_inverse=True)
    sums=np.stack([np.bincount(g,weights=x) for x in arr]+[np.bincount(g)],1)
    rng=np.random.default_rng(42)
    dist=[]
    for _ in range(100):
        z=sums[rng.integers(len(sums),size=(20,len(sums)))].sum(1)
        dist.extend(z[:,:-1]/z[:,[-1]])
    return np.quantile(dist,[.025,.975],axis=0).T
def report(names):
    with threadpool_limits(limits=1):
        ca,s=batch_predict(order[80:92],'cal',names)
        mu=s.mean(0)
        sd=s.std(0)
        w=fit_blend(ca,(s-mu)/sd)
        print(names,w,flush=True)
        a,n,y,p=layout(ca)
        ca_scores=(s-mu)/sd@w[1:-2]
        opt=LogisticRegression(C=100,max_iter=500).fit(calibrate(ca,ca_scores),y)
        assert opt.n_iter_[0]<500
        pd.DataFrame({'model':names,'mean':mu,'std':sd,'coef':w[1:-2]}).to_csv('weights.csv',index=False)
        settings={'intercept':opt.intercept_.tolist(),'coefficients':opt.coef_.tolist(),'cal':order[80:92],'audit':audit,'K':12}
        Path('frozen.json').write_text(json.dumps(settings))
        del s,ca
        assert not set(audit)&set(pilot)
        v,raw=batch_predict(audit,'dev',names,extra=True)
        refs=raw[:,-3:]
        raw=raw[:,:-3]
        a,n,y,p=layout(v)
        score=(raw-mu)/sd@w[1:-2]
        prob=opt.predict_proba(calibrate(v,score))[:,1]
        assert min(opt.coef_[0,0]+opt.coef_[0,-1]*np.log(n))>0
        data={}
        for name,q in [('Random',None)]+list(zip(['Category','Logit','YetiCPU'],refs.T))+list(zip(names,raw.T))+[('Blend',score)]:
            nd,h5=measure(v,q)
            h12=measure(v,q,12)[1]
            data[name]=[nd,h5*1000,h12*1000]
        np.savez(root/'audit_private.npz',raw=raw,score=score,prob=prob,n=n,y=y,user=v.user_id.values[a],day=v.day.values[a])
        result=pd.DataFrame({name:np.mean(arr,axis=1) for name,arr in data.items()},index=['NDCG','top5','top12']).T
        print(result)
        result.to_csv('audit.csv')
        diffs=[]
        for name in ['Random','YetiCPU',*names]:
            delta=np.array(data['Blend'])-np.array(data[name])
            for metric,avg,ci in zip(result.columns,delta.mean(1),bootstrap(v,delta)):
                diffs.append([name,metric,avg,*ci])
        pd.DataFrame(diffs,columns=['baseline','metric','delta','low','high']).to_csv('audit_ci.csv',index=False)
        eco=economics(v,prob)
        eco.to_csv('audit_economics.csv')
        print('K12',eco.loc[12].to_dict(),len(a),len(v),log_loss(y,prob),brier_score_loss(y,prob))
        slices=pd.DataFrame({'day':v.day.values[a],'length':pd.cut(n,[4,20,50,100,301]),'baseline':data['Random'][0],'blend':data['Blend'][0]})
        for col in ['day','length']:
            slices.groupby(col,observed=True).agg(count=('blend','size'),base=('baseline','mean'),blend=('blend','mean')).to_csv('audit_'+col+'.csv')
if __name__=='__main__':report(sys.argv[1:])
