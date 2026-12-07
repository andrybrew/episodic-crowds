import pandas as pd, numpy as np, pickle, json
d=pd.read_pickle('../../work/d.pkl'); top,_,_=pickle.load(open('../../work/top.pkl','rb'))
P=['W1','Int','W2','W3']
rp=d[d.reply_to_account_hash.notna()&(d.account_hash!=d.reply_to_account_hash)]
pairs=rp[['account_hash','reply_to_account_hash','period']].drop_duplicates(['account_hash','reply_to_account_hash','period'])
posts=d.groupby(['period','account_hash']).size()
rng=np.random.default_rng(11)
def topk(s,k): return list(s.sort_values(ascending=False).index[:k])
def prior(i,K=100): return set().union(*[set(top[q].index[:K]) for q in P[:i]])
obs=[len(set(top[p].index[:10])&prior(i)) for i,p in enumerate(P) if i>0]
obs_keep=[len(set(top[p].index[:10])&set(top[P[i-1]].index[:10])) for i,p in enumerate(P) if i>0]
print('obs from prior100',obs,np.mean(obs),'prior top10 staying',obs_keep)
R={'volume':[], 'nomem':[], 'stable':[]}
for it in range(500):
    # volume null: each period's distinct ties reassigned to authors active in period, prob ∝ their posts that period
    v=[];nm=[]
    for i,p in enumerate(P):
        if i==0: continue
        n=(pairs.period==p).sum(); pp=posts.loc[p]; w=pp.values/pp.values.sum()
        draws=rng.choice(len(pp),size=n,p=w); cnt=pd.Series(np.bincount(draws,minlength=len(pp)),index=pp.index)
        v.append(len(set(topk(cnt+rng.random(len(cnt))*1e-3,10))&prior(i)))
        tg=rp[rp.period==p].reply_to_account_hash.unique(); nm.append(len(set(rng.choice(tg,10,replace=False))&prior(i)))
    R['volume'].append(np.mean(v)); R['nomem'].append(np.mean(nm))
for it in range(100):
    sh=pairs.copy(); sh['period']=rng.permutation(sh.period.values)
    tops={p:sh[sh.period==p].groupby('reply_to_account_hash').size().pipe(lambda s:s+rng.random(len(s))*1e-3).sort_values(ascending=False) for p in P}
    vals=[len(set(tops[p].index[:10])&set().union(*[set(tops[q].index[:100]) for q in P[:i]])) for i,p in enumerate(P) if i>0]
    R['stable'].append(np.mean(vals))
out={k:[float(np.mean(x)),*map(float,np.percentile(x,[2.5,97.5]))] for k,x in R.items()}
out['obs']=float(np.mean(obs)); print(json.dumps(out,indent=1))
json.dump(out,open('../../outputs/silos/strat.json','w'))
