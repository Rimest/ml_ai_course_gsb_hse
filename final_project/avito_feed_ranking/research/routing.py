from checks import *
def route(ca,v,r):
    def scores(x,j):
        a,n,y,p=layout(x)
        s=r['scores']['Yeti'][j]
        t=r['scores']['Shallow'][j]
        y1=measure(x,s)[0]
        y2=measure(x,t)[0]
        return n,y1,y2,s,t
    n,a,b,_,_=scores(ca,1)
    cuts=[0,10,20,30,40,50,75,100,150,300]
    means=[np.where(n<=c,a,b).mean() for c in cuts]
    cut=cuts[np.argmax(means)]
    n,a,b,s,t=scores(v,2)
    hybrid=np.where(np.repeat(n<=cut,n),s,t)
    z,h=measure(v,hybrid)
    print('Порог по 13–14 сентября',cut,'NDCG 17–19 сентября',round(z.mean(),6),'Метки@5',round(h.mean()*1000,1))
    print('Интервал разницы с YetiRank',interval(v,z-a))
    rows=[]
    for label,q in [('Yeti',s),('Shallow',t),('Route',hybrid)]:
        table=economics(v,q.astype(float))
        # Берём только метки и число мест. Оценки порядка не являются вероятностями.
        rows.append([label,table.hits[12],table['C=4'][12],table['C=4'].idxmax(),table['C=4'].max()])
    return pd.DataFrame(rows,columns=['Модель','Метки@12','Сценарий K=12','Лучший K','Максимум'])
if __name__=='__main__':
    d=build()
    print(route(*split(d)[1:],fit(d)))
