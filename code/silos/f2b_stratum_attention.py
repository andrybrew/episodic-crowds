import pandas as pd, numpy as np, pickle
d=pd.read_pickle('../../work/d.pkl'); o=pd.read_pickle('../../work/o.pkl'); top,_,_=pickle.load(open('../../work/top.pkl','rb'))
P=['W1','Int','W2','W3']; rows=[]
for i,p in enumerate(P[1:],1):
    prior=set().union(*[set(top[q].index[:100]) for q in P[:i]])
    op=o[o.period==p].copy(); op['st']=op.account_hash.isin(prior); rows.append(op)
x=pd.concat(rows)
for m in [True,False]:
    y=x[x.multi==m]; print('multi' if m else 'single', 'posts',len(y),'stratum share posts',round(y.st.mean(),3),'reply share',round(y.nrep[y.st].sum()/y.nrep.sum(),3), 'bundling rate stratum/non', )
print('bundling rate: stratum',round(x[x.st].multi.mean(),3),'non',round(x[~x.st].multi.mean(),3))
# bootstrap by account for reply share in bundles
rng=np.random.default_rng(1); y=x[x.multi]; acc=y.groupby('account_hash').agg(r=('nrep','sum'),st=('st','first'))
bs=[]
for _ in range(2000):
    s=acc.sample(len(acc),replace=True,random_state=rng.integers(1e9)); bs.append(s.r[s.st].sum()/s.r.sum())
print('bundle reply share CI',np.percentile(bs,[2.5,97.5]))
# difference vs single: permutation of multi label within stratum status? simple: account-level bootstrap of difference
ys=x[~x.multi].groupby('account_hash').agg(r=('nrep','sum'),st=('st','first'))
bd=[]
for _ in range(2000):
    a=acc.sample(len(acc),replace=True,random_state=rng.integers(1e9)); b=ys.sample(len(ys),replace=True,random_state=rng.integers(1e9))
    bd.append(a.r[a.st].sum()/a.r.sum()-b.r[b.st].sum()/b.r.sum())
print('diff CI',np.percentile(bd,[2.5,50,97.5]))
