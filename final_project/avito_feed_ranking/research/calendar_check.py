from features import *
from collections import Counter
days=Counter()
with zipfile.ZipFile(os.environ.get('AVITO_ARCHIVE',root/'competition.zip')) as z:
    for p in z.namelist():
        if p.startswith('competition/train/impressions/part-'):
            x=pq.read_table(io.BytesIO(z.read(p)),columns=['timestamp'])['timestamp'].to_numpy()
            dates,c=np.unique((x.astype('int64')+10800)//86400,return_counts=True)
            days.update(dict(zip(map(str,dates.astype('datetime64[D]')),c.tolist())))
assert sum(days.values())==3151208
print(sorted(days.items()))
pd.Series(days).sort_index().to_csv(root/'calendar.csv')
