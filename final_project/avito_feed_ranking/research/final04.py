"""One frozen comparison. Run from research/. No post-test selection."""
from network import *
from scorecard import predictor
from decision03 import Selector
from wide import compute
from evaluate import layout
from policy03 import interval
from models import full
from catboost import CatBoostRanker
from types import SimpleNamespace
def holdout():
    with zipfile.ZipFile(os.environ.get('AVITO_ARCHIVE',root/'competition.zip')) as z:
        prefix='competition/val/'
        meta=json.loads(z.read(prefix+'item_embeddings/data.meta'))
        bank=np.frombuffer(z.read(prefix+'item_embeddings/data.memmap'),dtype=meta['dtype']).reshape(meta['shape'])
        assert bank.shape[1]==128
        blocks=[]
        for path in sorted(k for k in z.namelist() if k.startswith(prefix+'impressions/part-')):
            t=pq.read_table(io.BytesIO(z.read(path))).combine_chunks()
            assert 'pos' not in t.column_names
            v=compute(t.drop(['target']),bank)
            assert np.array_equal(v['n'],t['target'].chunk(0).value_lengths().to_numpy())
            ids=t['item_id'].chunk(0).flatten().to_numpy()
            keys=pd.DataFrame({'feed':np.repeat(v['feed'],v['n']),'item':ids})
            assert not keys.duplicated().any()
            blocks.append((v['x'],t['target'].chunk(0).flatten().to_numpy(),v['n'],v['feed'],v['user'],v['day']))
        assert len(blocks)==64
    d=tuple(np.concatenate(x) for x in zip(*blocks))
    assert len(d[2])==len(np.unique(d[3]))==14423
    return d
def score(d,app):
    x,y,n,f,u,day=d
    assert np.isfinite(x).all() and np.isin(y,[0,1]).all()
    safe=(x,np.zeros_like(y),n)
    df=pd.DataFrame(x.astype('f'),columns=fields)
    df['category_id']=df.category_id.astype('int32')
    df['dot']*=10000
    ref=json.loads(Path('linear04.json').read_text())
    norm=((df[full[:-1]].to_numpy(dtype=float)-ref['mean'])/ref['std']).astype('f')
    enc=(df.category_id.to_numpy()[:,None]==ref['categories']).astype('f')
    beta=np.array(ref['coef'])
    linear=norm@beta[:norm.shape[1]]+enc@beta[norm.shape[1]:]+ref['bias']
    raw={'Random':None,'Category':df.share.values+np.random.default_rng(42).random(len(y))*1e-10,'Logit':linear,
        'YetiCPU':CatBoostRanker().load_model(str(root/'gpu/yeti_cpu.cbm')).predict(df[full],thread_count=5)}
    for name in ['wide16_7:180','forest32:5120','plain512','splineAtt512']:
        raw[name]=predictor(name)(safe)
    s,k,picks,probs=app.select(x,n)
    raw['Blend02']=s
    frame=asdf(d)
    a,n,truth,p=layout(frame)
    stats={}
    for name,v in raw.items():
        z,h=measure(frame,v,5)
        stats[name]=np.stack([z,1000*h,1000*measure(frame,v,12)[1]],1)
    count=np.array([truth[j+idx].sum() for j,idx in zip(a,picks)])
    fixed=np.minimum(n,12)
    by=np.minimum(n,np.array(json.loads(Path('prefix03.json').read_text())['random_groups'])[np.digitize(n,[21,51,101])])
    hit12=stats['Blend02'][:,2]/1000
    rules={'Random12':(fixed,p/n*fixed),'Category12':(fixed,stats['Category'][:,2]/1000),
           'RandomLength':(by,p/n*by),'RandomSameSize':(k,p/n*k),'Blend12':(fixed,hit12),'Prob03':(k,count)}
    econ=[]
    values={}
    for name,(m,hits) in rules.items():
        values[name]=1000*(100*hits-4*m)
        econ.append([name,m.mean(),(m==0).mean(),hits.mean()*1000,values[name].mean()])
    eco=pd.DataFrame(econ,columns=['policy','places','skip','hits','rub_1000'])
    metrics=pd.DataFrame({name:r.mean(0) for name,r in stats.items()},index=['ndcg','hits5','hits12']).T
    agg=pd.DataFrame({'day':day,'ndcg':stats['Blend02'][:,0],'random':stats['Random'][:,0],'value':values['Prob03']}).groupby('day').agg(feeds=('ndcg','size'),mean_ndcg=('ndcg','mean'),random_ndcg=('random','mean'),scenario=('value','mean'))
    delta={'NDCG - Random':stats['Blend02'][:,0]-stats['Random'][:,0],
           'NDCG - Yeti':stats['Blend02'][:,0]-stats['YetiCPU'][:,0],
           'NDCG - MLP':stats['Blend02'][:,0]-stats['plain512'][:,0],
           **{'Prob03 - '+key:values['Prob03']-v for key,v in values.items() if key!='Prob03'}}
    ci=interval(SimpleNamespace(u=u,num=len(n)),list(delta.values()))
    spread=pd.DataFrame([[name,val.mean(),*z] for (name,val),z in zip(delta.items(),ci)],columns=['comparison','difference','low','high'])
    summary=dict(feeds=len(n),pairs=len(x),positives=int(p.sum()),predicted=float((probs*(np.arange(30)<k[:,None])).sum()/len(n)*1000),missing_item_vectors=int(df.missing.sum()))
    return metrics,eco,agg,spread,summary
def comparison(dev,test):
    base=pd.read_csv('comparison.csv',index_col=0)
    nn=pd.read_csv('network.csv')
    timer={'Random':0,'Category':0,'YetiCPU':base.loc['Yeti'].iloc[-1],'Logit':base.loc['Logit'].iloc[-1],
         'wide16_7:180':pd.read_csv('wide16_.csv').query("run=='wide16_7'").seconds_full.iloc[0],
         'forest32:5120':pd.read_csv('forest.csv').fit_seconds.sum()}
    for key in ['plain512','splineAtt512']:timer[key]=nn[nn.run==key].seconds.max()
    timer['Blend02']=sum(timer[k] for k in ['wide16_7:180','forest32:5120','plain512'])
    t=dev[0].add_prefix('dev_').join(test[0].add_prefix('test_'))
    t['fit_seconds']=pd.Series(timer)
    assert not t.isna().any().any()
    return t
def run(smoke=False):
    app=Selector()
    with threadpool_limits(limits=1):
        dev=score(combine(pilot,'dev'),app)
        if smoke:
            print(comparison(dev,dev));return
        test=score(holdout(),app)
        table=comparison(dev,test)
        table.to_csv('comparison04.csv')
        for tag,z in [('dev',dev),('test',test)]:
            z[1].to_csv(tag+'_econ04.csv',index=False)
            z[2].to_csv(tag+'_daily04.csv')
            z[3].to_csv(tag+'_ci04.csv',index=False)
            Path(tag+'_summary04.json').write_text(json.dumps(z[4]))
        print(table.round(5).to_string(),test[1].round(3).to_string(),test[4])
if __name__=='__main__':run('--smoke' in sys.argv)
