"""Подготовка целых лент. Рабочие данные остаются вне Git."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import zipfile,io,json,shutil,os

root=Path(os.environ.get("AVITO_WORK",Path(__file__).resolve().parents[1]/"private_work"))
basic=['f1','f2','f3','f4','f5']
sim=['cos','dot','missing']
hist=['share','last10','recent','in_feed','relative_cos','hist_mean','hist_max','hist_len']
def build():
    cache=root/'features_v1.parquet'
    if cache.exists(): return pd.read_parquet(cache)
    with zipfile.ZipFile(os.environ.get('AVITO_ARCHIVE',root/'competition.zip')) as z:
        prefix='competition/train/'
        meta=json.loads(z.read(prefix+'item_embeddings/data.meta'))
        path=Path(os.environ['AVITO_TRAIN_BIN']).resolve(strict=True) if 'AVITO_TRAIN_BIN' in os.environ else root/'train.bin'
        if not path.exists():
            with z.open(prefix+'item_embeddings/data.memmap') as src,path.open('xb') as dst:
                shutil.copyfileobj(src,dst,4194304)
        assert path.stat().st_size==np.prod(meta['shape']) and meta['dtype']=='int8'
        emb=np.memmap(path,dtype='int8',mode='r',shape=tuple(meta['shape']))
        parts=sorted(p for p in z.namelist() if p.startswith(prefix+'impressions/part-'))
        frames=[]
        for i in np.random.default_rng(42).choice(len(parts),4,replace=False):
            t=pq.read_table(io.BytesIO(z.read(parts[i]))).combine_chunks()
            assert not any(c.null_count for c in t.columns)
            def col(k):return t[k].chunk(0)
            n=col('target').value_lengths().to_numpy()
            assert n.min()>=5 and n.max()<=301
            data={k:np.repeat(col(k).to_numpy(),n) for k in ['feed_id','timestamp','user_id']}
            for k in ['item_id','category_id','target','item_id__embedding_idx','pos']+basic:
                assert np.array_equal(n,col(k).value_lengths().to_numpy())
                data[k]=col(k).flatten().to_numpy()
            idx=data.pop('item_id__embedding_idx')
            assert idx.min()>=-1 and idx.max()<len(emb)
            users=col('user_embedding').flatten().to_numpy().reshape(len(n),128).astype('f')
            h=col('history__category_id')
            hi=col('history__item_id__embedding_idx')
            assert np.array_equal(h.value_lengths().to_numpy(),hi.value_lengths().to_numpy())
            # Читаем нужные строки крупными блоками в порядке индекса.
            seq=[x.values.to_numpy()[:10] for x in hi]
            keys,inv=np.unique(np.r_[idx,np.concatenate(seq)],return_inverse=True)
            assert keys.min()>=-1 and keys.max()<len(emb)
            bank=emb[keys.clip(min=0)]
            bank[keys==-1]=0
            extra=np.empty((len(idx),len(sim+hist)),dtype='f')
            a=0
            b=len(idx)
            for j,m in enumerate(n):
                sl=slice(a,a+m)
                c=data['category_id'][sl]
                y=h[j].values.to_numpy()
                assert len(y)<=256
                def freq(values):
                    return np.bincount(values,minlength=54)[c]/max(1,len(values))
                v=bank[inv[sl]].astype('f')
                u=users[j]
                dot=v@u
                norm=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1)
                cos=norm@(u/max(np.linalg.norm(u),1))
                q=bank[inv[b:b+len(seq[j])]].astype('f')
                q=q[seq[j]>=0]
                if len(q):
                    aff=norm@(q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1)).T
                    avg,peak=aff.mean(1),aff.max(1)
                else: avg=peak=np.zeros(m)
                weights=np.exp2(-np.arange(len(y))/10)
                recent=np.bincount(y,weights=weights,minlength=54)[c]/max(1,weights.sum())
                extra[sl]=np.column_stack([cos,dot,idx[sl]<0,freq(y),freq(y[:10]),recent,
                    freq(c),cos-cos.mean(),avg,peak,np.full(m,len(y))])
                a+=m
                b+=len(seq[j])
            data.update(dict(zip(sim+hist,extra.T)))
            frames.append(pd.DataFrame(data))
            print('Блок',i,'лент',len(n),flush=True)
        df=pd.concat(frames,ignore_index=True)
    df['day']=(pd.to_datetime(df.timestamp,unit='s',utc=True).dt.tz_convert('Europe/Moscow').dt.day).astype('int8')
    assert df.day.between(6,19).all() and df.target.isin([0,1]).all()
    assert df.feed_id.nunique()==sum(len(f.feed_id.unique()) for f in frames)
    assert np.isfinite(df[basic+sim+hist]).all().all()
    df.to_parquet(cache,index=False)
    return df
if __name__=='__main__':print(build().shape)
