import pandas as pd, numpy as np
exec(open('f1_segregation.py').read().split("obs=count(X)")[0])
rng=np.random.default_rng(9); days=d.day.values; groups=[np.where(days==u)[0] for u in np.unique(days)]
res=[]
for k in range(100):
    Y=X.copy()
    for g in groups:
        for j in range(5): Y[g,j]=X[rng.permutation(g),j]
    res.append(count(Y))
print(np.mean([r[0] for r in res]),np.mean([r[1] for r in res]))
for p in ['fires-mbg','economy-mbg','fires-economy']:
    v=np.array([r[2][p] for r in res]); print(p,v.mean(),v.std())
