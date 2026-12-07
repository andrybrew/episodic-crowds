import pandas as pd, numpy as np, pickle
d=pd.read_pickle('../../work/d.pkl'); top,_,_=pickle.load(open('../../work/top.pkl','rb'))
P=['W1','Int','W2','W3']
rp=d[d.reply_to_account_hash.notna()&(d.account_hash!=d.reply_to_account_hash)]
pairs=rp[['account_hash','reply_to_account_hash','period']].drop_duplicates()
posts=d.groupby(['period','account_hash']).size(); rng=np.random.default_rng(5)
for K in [50,200]:
    pr=lambda i:set().union(*[set(top[q].index[:K]) for q in P[:i]])
    obs=np.mean([len(set(top[p].index[:10])&pr(i)) for i,p in enumerate(P) if i>0])
    R=[]
    for it in range(300):
        v=[]
        for i,p in enumerate(P):
            if i==0: continue
            n=(pairs.period==p).sum(); pp=posts.loc[p]; w=pp.values/pp.values.sum()
            c=pd.Series(np.bincount(rng.choice(len(pp),n,p=w),minlength=len(pp))+rng.random(len(pp))*1e-3,index=pp.index)
            v.append(len(set(c.sort_values(ascending=False).index[:10])&pr(i)))
        R.append(np.mean(v))
    print(K,obs,np.mean(R),np.percentile(R,[2.5,97.5]))
