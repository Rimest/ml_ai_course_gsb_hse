"""03. Compare calendar windows on equally sized sets of complete feeds."""
from wide import *
from catboost import CatBoostRanker
from itertools import chain
import gc,subprocess
dest=root/'windows'
dest.mkdir(parents=True, exist_ok=True)
def subset(i,days):
    with np.load(shard(i)) as z:
        select=np.isin(z['day'],days)
        take=np.repeat(select,z['n'])
        return (z['x'][take],z['y'][take],*(z[k][select] for k in ['n','feed','user','day']))
def matrix(x):
    df=pd.DataFrame(x.astype('f'),columns=fields,copy=False)
    df['category_id']=df.category_id.astype('int32')
    return df
def train(start,stop,cap=48000):
    days=list(range(start,stop+1))
    seq=order[32:96]
    feed=[]
    for i in seq:
        with np.load(shard(i)) as z:feed.extend(z['feed'][np.isin(z['day'],days)])
    assert len(feed)>=cap
    keys=np.random.default_rng(42).choice(feed,cap,replace=False)
    frames=[]
    for i in seq:
        with np.load(shard(i)) as z:
            m=np.isin(z['feed'],keys)
            mask=np.repeat(m,z['n'])
            a=matrix(z['x'][mask])
            a['feed_id']=np.repeat(z['feed'][m],z['n'][m])
            a['y']=z['y'][mask]
            frames.append(a)
    d=pd.concat(frames,ignore_index=True)
    del frames
    assert d.feed_id.nunique()==cap
    name=f'window_{start}_{stop}'
    t=time.monotonic()
    model=CatBoostRanker(task_type='GPU',devices='0',gpu_ram_part=.62,iterations=160,depth=7,learning_rate=.1,
        random_seed=42,thread_count=6,allow_writing_files=False,verbose=False,loss_function='QueryRMSE',
        l2_leaf_reg=4,one_hot_max_size=60,cat_features=['category_id'],border_count=64)
    model.fit(d[fields],d.y,group_id=d.feed_id)
    model.save_model(str(dest/(name+'.cbm')))
    print(name,len(d),round(time.monotonic()-t,1),flush=True)
    return [name,cap,len(d),time.monotonic()-t]
windows=[(6,7),(8,9),(10,12),(11,12),(6,12)]
if __name__=='__main__':
    rows=[]
    for lo,hi in windows:
        rows.append(train(lo,hi))
        pd.DataFrame(rows,columns=['name','feeds','pairs','seconds']).to_csv('window_fit.csv',index=False)
        gc.collect()
        print(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits']).decode().strip(),flush=True)
        time.sleep(5)
