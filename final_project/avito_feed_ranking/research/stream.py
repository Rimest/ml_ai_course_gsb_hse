from wide import *
class Cache:
    def __init__(self,ix):
        self.idx=ix
        self.raw=np.empty((len(ix),128),dtype='int8')
    def __len__(self):return 81557944
    def __getitem__(self,idx):
        assert np.array_equal(self.idx,idx)
        return self.raw
def get_keys(z,path):
    t=pq.read_table(io.BytesIO(z.read(path)),columns=['item_id__embedding_idx','history__item_id__embedding_idx']).combine_chunks()
    a,b=[t[k].chunk(0) for k in range(2)]
    n=b.value_lengths().to_numpy()
    idx=np.arange(32)[None,:]+b.offsets.to_numpy()[:-1,None]
    idx=np.where(np.arange(32)[None,:]<n[:,None],idx,0)
    hi=b.flatten().to_numpy()[idx]
    hi[np.arange(32)[None,:]>=n[:,None]]=0
    return Cache(np.r_[a.flatten().to_numpy(),hi.ravel()].clip(min=0))
def load(caches):
    block=2**21
    with open(Path(os.environ['AVITO_TRAIN_BIN']).resolve(strict=True) if 'AVITO_TRAIN_BIN' in os.environ else root/'train.bin','rb',buffering=0) as f:
        for i in range(0,81557944,block):
            b=np.fromfile(f,dtype='int8',count=block*128).reshape(-1,128)
            for cache in caches:
                j=np.flatnonzero((cache.idx>=i)&(cache.idx<i+len(b)))
                cache.raw[j]=b[cache.idx[j]-i]
def process(start,end,batch):
    legacy=os.environ.get('AVITO_LEGACY_TRAIN')=='1'
    if legacy:
        if any(out.glob('s*.npz')):raise RuntimeError('Legacy replay requires an empty directory')
        (out/'feature_version.txt').write_text('legacy-1')
    else:verify_cache_version()
    with zipfile.ZipFile(os.environ.get('AVITO_ARCHIVE',root/'competition.zip')) as z, threadpool_limits(limits=1):
        files=sorted(k for k in z.namelist() if k.startswith('competition/train/impressions/part-'))
        pending=[i for i in order[start:end] if not shard(i).exists()]
        for k in range(0,len(pending),batch):
            t0=time.time()
            group=pending[k:k+batch]
            caches=[get_keys(z,files[i]) for i in group]
            load(caches)
            print('Gather',k,len(group),round(time.time()-t0,2),flush=True)
            for i,cache in zip(group,caches):
                data=(compute_legacy if legacy else compute)(pq.read_table(io.BytesIO(z.read(files[i]))),cache)
                with open(out/'batch.tmp','wb') as f:np.savez(f,**data)
                (out/'batch.tmp').replace(shard(i))
                print(order.index(i),i,len(data['y']),round(time.time()-t0,2),round(psutil.virtual_memory().available/1e9,1),flush=True)
                assert shutil.disk_usage(out).free>10e9
            del caches,cache,data
if __name__=='__main__':process(*map(int,sys.argv[1:]))
