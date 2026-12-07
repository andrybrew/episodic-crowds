import pandas as pd, numpy as np, json
d=pd.read_pickle('../../work/d.pkl'); I=['issue_protest','issue_fires','issue_credential','issue_economy','issue_mbg']
d['day']=d.created_at_utc.str[:10]
d['ts']=pd.to_datetime(d.created_at_utc)
first=d.sort_values('ts').groupby('conversation_root_id').head(1).set_index('conversation_root_id')
size=d.groupby('conversation_root_id').size()
X=d[I].values.astype(bool)
op=first[I].values.astype(bool); opn=op.sum(1)
roots=first.index.values
sel=(opn==1)&(size.reindex(roots).values>1)
print('conv trees single-issue opening',sel.sum())
isfirst=d.post_id.isin(first.post_id).values
reps=~isfirst
rid={r:i for i,r in enumerate(roots)}
ri=d.conversation_root_id.map(rid).values
def count(Xr):
    T=np.zeros((len(roots),5),bool)
    np.logical_or.at(T,ri[reps],Xr[reps])
    add=(T & ~op).any(1)
    return int((add&sel).sum())
obs=count(X); rng=np.random.default_rng(3)
days=d.day.values; groups=[np.where((days==u)&reps)[0] for u in np.unique(days)]
res=[]
for k in range(300):
    Y=X.copy()
    for g in groups: Y[g]=X[rng.permutation(g)]
    res.append(count(Y))
res=np.array(res); print(obs,res.mean(),np.percentile(res,[2.5,97.5]))
json.dump({'n_sel':int(sel.sum()),'obs':obs,'null':[res.mean(),*np.percentile(res,[2.5,97.5])]},open('../../outputs/silos/add.json','w'),default=float)
