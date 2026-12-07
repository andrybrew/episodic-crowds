import os; os.makedirs('../../work',exist_ok=True); os.makedirs('../../outputs/silos/figures',exist_ok=True)
import pandas as pd, numpy as np
d=pd.read_csv('../../data/post_ids.csv',dtype={'post_id':str,'conversation_root_id':str})
I=['issue_protest','issue_fires','issue_credential','issue_economy','issue_mbg']
d['n']=d[I].sum(1)
print(len(d), d.account_hash.nunique(), d.period.value_counts().to_dict())
P=['W1','Int','W2','W3']
# anchors per period: distinct repliers
rp=d[d.reply_to_account_hash.notna() & (d.reply_to_account_hash!=d.account_hash)]
top={}
for p in P:
    s=rp[rp.period==p].groupby('reply_to_account_hash').account_hash.nunique().sort_values(ascending=False)
    top[p]=s
strat100=set().union(*[set(top[p].index[:100]) for p in P])
strat10=set().union(*[set(top[p].index[:10]) for p in P])
print('stratum100 size',len(strat100),'top10 union',len(strat10))
# originals multi-issue
o=d[d.is_original_post==1]
o=o[o.n>=1]
o['multi']=o.n>=2
o['s100']=o.account_hash.isin(strat100); o['s10']=o.account_hash.isin(strat10)
print('orig issue-labelled',len(o),'multi',o.multi.sum())
print(o.groupby('s100').multi.agg(['sum','count','mean']))
print(o.groupby('s10').multi.agg(['sum','count','mean']))
# exposure: replies (distinct repliers) in trees rooted at these originals
tree=d.groupby('conversation_root_id').agg(nrep=('is_original_post',lambda x:(x==0).sum()), nacc=('account_hash','nunique'))
o=o.join(tree,on='post_id')
o['nrep']=o.nrep.fillna(0)
g=o[o.multi].groupby('s100').agg(posts=('post_id','count'),replies=('nrep','sum'),withrep=('nrep',lambda x:(x>0).sum()))
print(g, g.replies/g.replies.sum())
g=o[o.multi].groupby('s10').agg(posts=('post_id','count'),replies=('nrep','sum'),withrep=('nrep',lambda x:(x>0).sum()))
print(g, g.replies/g.replies.sum())
# share of all replies to single-issue too
print(o.groupby(['multi','s100']).nrep.agg(['sum','mean','median','count']))
# concentration: top accounts share of replies to multi-issue posts
m=o[o.multi].groupby('account_hash').nrep.sum().sort_values(ascending=False)
print('multi bundles: authors',len(m),'top10 share',m[:10].sum()/m.sum(),'top1% share',m[:max(1,len(m)//100)].sum()/m.sum(), 'top20', m[:20].sum()/m.sum())
s=o[~o.multi].groupby('account_hash').nrep.sum().sort_values(ascending=False)
print('single: authors',len(s),'top10 share',s[:10].sum()/s.sum(),'top1%',s[:max(1,len(s)//100)].sum()/s.sum())
o.to_pickle('../../work/o.pkl'); d.to_pickle('../../work/d.pkl')
import pickle; pickle.dump((top,strat100,strat10),open('../../work/top.pkl','wb'))
