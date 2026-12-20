"""Streaming train feature preparation in independent shards. No val/test reads."""
from features import *
import time,sys,psutil
from threadpoolctl import threadpool_limits
out=Path(os.environ.get('AVITO_SHARDS',root/'wide'))
out.mkdir(parents=True,exist_ok=True)
pilot=[224,45,334,394]
other=np.random.default_rng(20261213).permutation(sorted(set(range(512))-set(pilot))).tolist()
audit=other[-24:]
order=pilot+other
new=['cos_z','cos_max_gap','cat_cos_gap','cat_best','cat_recent_share','cat_age','cat_unique',
     'session_cos','last_sim','max32','mean32','max_decay','hist_cos_sd','top3','max_gap','mean_gap',
     'cos_rank','sim_rank','vec_norm','hist_valid','feed_size']+['ev'+str(i) for i in range(1,11)]
fields=basic+sim+hist+new+['category_id']
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1)
def compute(t,bank):
    """Canonicalize before vector arithmetic and restore caller order afterwards."""
    import pyarrow as pa
    import pyarrow.compute as pc
    t=t.combine_chunks()
    cols=['item_id','category_id','item_id__embedding_idx',*basic]
    ids=t['item_id'].chunk(0)
    n=ids.value_lengths().to_numpy()
    if np.any(n<5) or np.any(n>301):
        raise ValueError('Invalid feed size')
    for k in cols+(['target'] if 'target' in t.column_names else []):
        if not np.array_equal(n,t[k].chunk(0).value_lengths().to_numpy()):
            raise ValueError(f'Candidate alignment error in {k}')
    g=np.repeat(np.arange(len(n)),n)
    # Do not use the target or historical position to break ties.
    perm=np.lexsort(tuple(t[k].chunk(0).flatten().to_numpy() for k in cols[::-1])+(g,))
    for k in cols:
        j=t.schema.get_field_index(k)
        old=t[k].chunk(0)
        ordered=pa.ListArray.from_arrays(np.r_[0,np.cumsum(n)].astype('i'),pc.take(old.flatten(),perm))
        t=t.set_column(j,k,ordered)
    class Gather:
        def __len__(self):return len(bank)
        def __getitem__(self,indices):
            orig=indices.copy()
            orig[perm]=indices[:len(perm)]
            raw=bank[orig]
            raw[:len(perm)]=raw[perm]
            return raw
    result=compute_legacy(t,Gather())
    x=result['x']
    restored=np.empty_like(x)
    restored[perm]=x
    result['x']=restored
    return result
def compute_legacy(t,bank):
    # All rows within a feed remain contiguous. Length and day are per-feed fields.
    t=t.combine_chunks()
    col=lambda k:t[k].chunk(0)
    arr=lambda k:col(k).flatten().to_numpy()
    n=col('item_id').value_lengths().to_numpy().astype('i')
    for key in ['category_id','item_id__embedding_idx',*basic]:
        if not np.array_equal(n,col(key).value_lengths().to_numpy()):
            raise ValueError(f'Candidate alignment error in {key}')
    assert n.min()>=5 and n.max()<=301
    a=np.r_[0,np.cumsum(n)[:-1]]
    g=np.repeat(np.arange(len(n),dtype='i'),n)
    c=arr('category_id').astype('i')
    assert c.min()>=0 and c.max()<=53
    key=g*54+c
    h=col('history__category_id').value_lengths().to_numpy()
    for field in ['history__event_type','history__item_id__embedding_idx']:
        if not np.array_equal(h,col(field).value_lengths().to_numpy()):
            raise ValueError(f'History alignment error in {field}')
    hc=arr('history__category_id').astype('i')
    hg=np.repeat(np.arange(len(n),dtype='i'),h)
    hk=hg*54+hc
    hp=np.arange(len(hk))-np.repeat(np.cumsum(h)-h,h)
    he=arr('history__event_type').astype('i')
    ds=len(n)*54
    count=np.bincount(hk,minlength=ds)
    def bycat(w):
        return np.bincount(hk,w,minlength=ds)[key]
    def rel(w):
        return bycat(w)/np.maximum(1,np.bincount(hg,w,minlength=len(n))[g])
    z={k:arr(k) for k in basic}
    z['category_id']=c
    z['hist_len']=h[g]
    z['feed_size']=n[g]
    z['in_feed']=np.bincount(key,minlength=ds)[key]/n[g]
    z['share']=count[key]/np.maximum(1,h[g])
    z['recent']=rel(np.exp2(-hp/10))
    z['last10']=rel(hp<10)
    z['cat_recent_share']=rel(np.exp2(-hp/2))
    age=np.full(ds,257,dtype='i')
    np.minimum.at(age,hk,hp)
    z['cat_age']=age[key]
    z['cat_unique']=(count.reshape(-1,54)>0).sum(1)[g]
    for i in range(1,11):
        z['ev'+str(i)]=bycat(he==i)/np.maximum(1,count[key])
    # Gather up to 32 most recent history positions, excluding missing vectors.
    ix=arr('item_id__embedding_idx')
    hi=arr('history__item_id__embedding_idx')
    assert ix.min()>=-1 and ix.max()<len(bank) and hi.min()>=-1 and hi.max()<len(bank)
    ixh=np.full((len(n),32),-1,dtype='i')
    use=hp<32
    ixh[hg[use],hp[use]]=hi[use]
    all_ix=np.r_[ix,ixh.ravel()]
    raw=bank[all_ix.clip(min=0)]
    raw[all_ix<0]=0
    q=unit(raw[len(g):].reshape(-1,32,128).astype('f'))
    ok=ixh>=0
    user=arr('user_embedding').reshape(-1,128).astype('f')
    z['missing']=ix<0
    z['hist_valid']=ok.sum(1)[g]
    for name in ['dot','cos','vec_norm','session_cos','last_sim','hist_mean','hist_max','max32','mean32','max_decay','hist_cos_sd','top3']:
        z[name]=np.empty(len(g),dtype='f')
    # Matrix multiplication per feed avoids expanding the history for every candidate.
    for j in range(len(n)):
        s=slice(a[j],a[j]+n[j])
        mat=raw[s].astype('f')
        z['dot'][s]=mat@user[j]
        norms=np.linalg.norm(mat,axis=1)
        z['vec_norm'][s]=norms
        mat/=np.maximum(norms[:,None],1)
        z['cos'][s]=mat@(user[j]/max(1,np.linalg.norm(user[j])))
        b=mat@q[j].T
        z['session_cos'][s]=mat@unit(q[j].sum(0))
        z['last_sim'][s]=b[:,0]
        z['max_decay'][s]=(b*np.exp2(-np.arange(32,dtype='f')/10)).max(1)
        sub=b[:,:10][:,ok[j,:10]]
        z['hist_mean'][s]=sub.mean(1) if sub.size else 0
        z['hist_max'][s]=sub.max(1) if sub.size else 0
        sub=b[:,ok[j]]
        if sub.size:
            z['max32'][s]=sub.max(1)
            z['mean32'][s]=sub.mean(1)
            z['hist_cos_sd'][s]=sub.std(1)
            z['top3'][s]=np.sort(sub,axis=1)[:,-3:].mean(1)
        else:
            for k in ['max32','mean32','hist_cos_sd','top3']:z[k][s]=0
    def avg(v):return (np.add.reduceat(v,a)/n)[g]
    cos=z['cos']
    z['relative_cos']=cos-avg(cos)
    z['cos_z']=z['relative_cos']/np.maximum(np.sqrt(avg(z['relative_cos']**2)),1e-5)
    z['cos_max_gap']=cos-np.maximum.reduceat(cos,a)[g]
    best=np.full(ds,-2,dtype='f')
    np.maximum.at(best,key,cos)
    z['cat_cos_gap']=cos-best[key]
    z['cat_best']=(cos==best[key])
    z['max_gap']=z['max32']-avg(z['max32'])
    z['mean_gap']=z['mean32']-avg(z['mean32'])
    for k,v in [('cos_rank',cos),('sim_rank',z['max32'])]:
        z[k]=pd.Series(v).groupby(g,sort=False).rank(method='average',pct=True).to_numpy()
    z['dot']=z['dot']/10000
    mat=np.column_stack([z[k] for k in fields]).astype('e')
    assert np.isfinite(mat).all()
    result=dict(x=mat,n=n,feed=col('feed_id').to_numpy(),user=col('user_id').to_numpy(),
        day=pd.to_datetime(col('timestamp').to_numpy(),unit='s',utc=True).tz_convert('Europe/Moscow').day.to_numpy().astype('b'))
    if 'target' in t.column_names:
        if not np.array_equal(n,col('target').value_lengths().to_numpy()):
            raise ValueError('Target alignment error')
        result['y']=arr('target')
    return result
def shard(i):return out/f's{i:03}.npz'
def verify_cache_version():
    version=out/'feature_version.txt'
    if version.exists():
        if version.read_text().strip()!='canonical-1':
            raise RuntimeError('Unknown feature version. Choose an empty AVITO_SHARDS folder.')
    elif any(out.glob('s*.npz')):
        if not all(shard(i).exists() for i in order):
            raise RuntimeError('Do not mix legacy and canonical shards. Select an empty AVITO_SHARDS folder.')
    else:
        version.write_text('canonical-1')
def prepare(start,end):
    verify_cache_version()
    bank=np.memmap(Path(os.environ['AVITO_TRAIN_BIN']).resolve(strict=True) if 'AVITO_TRAIN_BIN' in os.environ else root/'train.bin',mode='r',dtype='int8').reshape(-1,128)
    with zipfile.ZipFile(os.environ.get('AVITO_ARCHIVE',root/'competition.zip')) as z, threadpool_limits(limits=1):
        files=sorted(k for k in z.namelist() if k.startswith('competition/train/impressions/part-'))
        for step,i in enumerate(order[start:end],start):
            if shard(i).exists():continue
            t0=time.time()
            data=compute(pq.read_table(io.BytesIO(z.read(files[i]))),bank)
            with open(out/'work.tmp','wb') as f:np.savez(f,**data)
            (out/'work.tmp').replace(shard(i))
            print(step,i,len(data['y']),round(time.time()-t0,2),round(psutil.virtual_memory().available/1e9,1),flush=True)
            assert shutil.disk_usage(out).free>10e9
if __name__=='__main__':prepare(int(sys.argv[1]),int(sys.argv[2]))
