from wide import *
from gpu_grid import run,folder
from evaluate import measure,interval
def block(i,mode):
    with np.load(shard(i)) as q:
        day=q['day']
        # Skip anomalous timestamps on 15 and 20 September.
        mask={'train':(day>=6)&(day<=12),'cal':(day>=13)&(day<=14),'dev':(day>=17)&(day<=19)}[mode]
        take=np.repeat(mask,q['n'])
        return q['x'][take],q['y'][take],q['n'][mask],q['feed'][mask],q['user'][mask],day[mask]
def frame(parts,mode):
    df=[]
    for i in parts:
        x,y,n,f,u,d=block(i,mode)
        b=pd.DataFrame(x.astype('f'),columns=fields,copy=False)
        b['category_id']=b.category_id.astype('int32')
        b['target']=y
        b['feed_id']=np.repeat(f,n)
        b['user_id']=np.repeat(u,n)
        b['day']=np.repeat(d,n)
        df.append(b)
    return pd.concat(df,ignore_index=True)
if __name__=='__main__':
    size=int(sys.argv[1])
    v=frame(pilot,'dev')
    t=frame(order[:size],'train')
    print(size,len(t),t.feed_id.nunique(),flush=True)
    plan=[('QuerySoftMax',6,.12,240),('YetiRank',5,.15,320),('Logloss',6,.085,320),
            ('QueryRMSE',7,.09,240),('YetiRank',7,.12,320),('QuerySoftMax',8,.085,320),
            ('YetiRank',6,.2,300,123,8),('QuerySoftMax',5,.2,360,123,8)]
    if size==4:plan=[('QuerySoftMax',6,.13,240),('YetiRank',4,.13,320),('YetiRank',6,.15,240)]
    if size>=24:plan=plan[:3]
    run(t,v,fields,'wide'+str(size)+'_',plan)
