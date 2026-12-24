from wide import *
def verify():
    stats=[]
    seen=[]
    for i in order:
        with np.load(shard(i)) as q:
            day=q['day']
            feeds=q['feed']
            seen.append(feeds)
            n=q['n']
            a=np.r_[0,np.cumsum(n)[:-1]]
            y=q['y']
            assert n.sum()==len(y) and n.min()>=5 and n.max()<=301
            assert np.all((y==0)|(y==1))
            p=np.add.reduceat(y,a)
            assert p.min()>=1
            for d in np.unique(day):
                take=day==d
                stats.append([i,d,take.sum(),n[take].sum(),p[take].sum()])
    ids=np.concatenate(seen)
    assert len(ids)==len(np.unique(ids))==3151208
    summary=pd.DataFrame(stats,columns='block day feeds candidates positives'.split())
    summary.to_csv('coverage.csv',index=False)
    grouped=summary.groupby('day').sum().drop(columns='block')
    cal=pd.read_csv(root/'calendar.csv',index_col=0)
    np.testing.assert_array_equal(grouped.feeds,cal.iloc[:,0])
    print(grouped)
    print('Train',grouped.loc[6:12].sum())
    print('Calibration',grouped.loc[13:14].sum())
    print('Late',grouped.loc[17:19].sum())
    print('Full',grouped.sum())
    print('Held-out',summary.query('block in @audit and day>=17 and day<=19').sum())
if __name__=='__main__':verify()
