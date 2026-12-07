import pandas as pd, numpy as np, json
d=pd.read_pickle('../../work/d.pkl')
I=['issue_protest','issue_fires','issue_credential','issue_economy','issue_mbg']
d['day']=d.created_at_utc.str[:10]
root=d.conversation_root_id.values
tsize=d.groupby('conversation_root_id').size()
conv=set(tsize[tsize>1].index)
X=d[I].values.astype(bool)
rid,rinv=np.unique(root,return_inverse=True)
isconv=np.isin(rid,list(conv))
def count(X):
    T=np.zeros((len(rid),5),bool)
    np.logical_or.at(T,rinv,X)
    m=T.sum(1)>=2
    pairs={}
    for a in range(5):
        for b in range(a+1,5): pairs[f'{I[a][6:]}-{I[b][6:]}']=int((T[:,a]&T[:,b]).sum())
    return int(m.sum()), int((m&isconv).sum()), pairs
obs=count(X); print('obs',obs[:2], obs[2])
rng=np.random.default_rng(7); days=d.day.values
groups=[np.where(days==u)[0] for u in np.unique(days)]
res=[]
for k in range(300):
    Y=X.copy()
    for g in groups: Y[g]=X[rng.permutation(g)]
    res.append(count(Y))
a=np.array([r[0] for r in res]); b=np.array([r[1] for r in res])
out={'all_obs':obs[0],'all_null':[a.mean(),*np.percentile(a,[2.5,97.5])],'conv_obs':obs[1],'conv_null':[b.mean(),*np.percentile(b,[2.5,97.5])],'pairs':{}}
for p in obs[2]:
    v=np.array([r[2][p] for r in res]); out['pairs'][p]=[obs[2][p],v.mean(),(obs[2][p]-v.mean())/v.std()]
print(json.dumps(out,indent=1,default=float))
json.dump(out,open('../../outputs/silos/seg.json','w'),default=float)
