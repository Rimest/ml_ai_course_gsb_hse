from evaluate import *
import traceback,time
folder=root/'gpu'
folder.mkdir(parents=True, exist_ok=True)
def experiment(x,y,cols,name,loss,depth,lr,it,seed=42,reg=4):
    opt=dict(task_type='GPU',devices='0',gpu_ram_part=.68,iterations=it,depth=depth,learning_rate=lr,random_seed=seed,
             thread_count=6,allow_writing_files=False,verbose=False,loss_function=loss,l2_leaf_reg=reg,one_hot_max_size=60,
             cat_features=['category_id'],border_count=64)
    t=time.monotonic()
    if loss=='Logloss':
        m=CatBoostClassifier(**opt).fit(x[cols],x.target)
    else:
        m=CatBoostRanker(**opt).fit(x[cols],x.target,group_id=x.feed_id)
    seconds=time.monotonic()-t
    m.save_model(str(folder/(name+'.cbm')))
    results=[]
    for end in sorted(set([it//4,it//2,it])):
        s=m.predict(y[cols],ntree_end=end,thread_count=6,**({'prediction_type':'RawFormulaVal'} if loss=='Logloss' else {}))
        nd,h=measure(y,s)
        results.append([name,len(x),loss,depth,lr,end,seed,reg,seconds,nd.mean(),h.mean()*1000,measure(y,s,12)[1].mean()*1000])
    print(name,round(seconds,2),np.round([a[9] for a in results],6),flush=True)
    return pd.DataFrame(results,columns='run rows loss depth lr trees seed l2 seconds_full ndcg hit5 hit12'.split())
def run(x,y,cols,prefix,configs):
    path=Path(__file__).parent/(prefix+'.csv')
    for j,c in enumerate(configs):
        name=prefix+str(j)
        if path.exists() and name in pd.read_csv(path).run.tolist():continue
        try:
            t=experiment(x,y,cols,name,*c)
            t.to_csv(path,mode='a',header=not path.exists(),index=False)
        except Exception:
            traceback.print_exc()
            if j==0:raise
if __name__=='__main__':
    x,_,y=split(build())
    run(x,y,full,'pilot_gpu',[('Logloss',5,.12,240),('YetiRank',6,.15,240),('QuerySoftMax',6,.13,240),
        ('QueryRMSE',6,.1,220),('Logloss',8,.085,240),('YetiRank',4,.13,320),('YetiRank',8,.09,200)])
