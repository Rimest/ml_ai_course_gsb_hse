"""Fit independent CatBoost rankers on disjoint feeds, then average the raw scores."""
from wide_grid import *
from catboost import CatBoostRanker,sum_models
import gc
def ensemble():
    dev=frame(pilot,'dev')
    all_models=[]
    scores=[]
    history=[]
    for j in range(32):
        ids=order[j*16:j*16+16]
        path=folder/f'bag{j:02}.cbm'
        if not path.exists():
            t=time.monotonic()
            b=frame(ids,'train')
            a=time.monotonic()
            model=CatBoostRanker(task_type='GPU',devices='0',gpu_ram_part=.64,
                iterations=160,depth=7,learning_rate=.10,random_seed=42+j,thread_count=6,
                allow_writing_files=False,verbose=False,loss_function='QueryRMSE',l2_leaf_reg=4,
                one_hot_max_size=60,cat_features=['category_id'],border_count=64)
            model.fit(b[fields],b.target,group_id=b.feed_id)
            elapsed=time.monotonic()-a
            model.save_model(str(path))
            print('partition',j,'rows',len(b),'train sec',round(elapsed,2),flush=True)
            del b
            gc.collect()
        else:
            model=CatBoostRanker().load_model(str(path))
            elapsed=np.nan
        scores.append(model.predict(dev[fields],thread_count=6))
        all_models.append(model)
        mean=np.mean(scores,axis=0)
        nd,h=measure(dev,mean)
        history.append([j+1,(j+1)*16,elapsed,measure(dev,scores[-1])[0].mean(),nd.mean(),h.mean()*1000,measure(dev,mean,12)[1].mean()*1000])
        pd.DataFrame(history,columns='models shards fit_seconds single_ndcg ndcg hit5 hit12'.split()).to_csv('forest.csv',index=False)
        if j+1 in (4,8,16,32):
            avg=sum_models(all_models,weights=[1/(j+1)]*(j+1))
            pred=avg.predict(dev[fields],thread_count=4,prediction_type='RawFormulaVal')
            np.testing.assert_allclose(mean,pred,atol=2e-6)
            avg.save_model(str(folder/('forest'+str(j+1)+'.cbm')))
            print('Verified',j+1,round(nd.mean(),6),flush=True)
        if np.isfinite(elapsed):
            time.sleep(3)
            pathT=root/'telemetry.csv'
            while pathT.exists() and time.time()-pathT.stat().st_mtime<30 and float(pathT.read_text().splitlines()[-1].split(',')[1])>=85:
                time.sleep(4)
if __name__=='__main__':ensemble()
