import pandas as pd, numpy as np, pickle
d=pd.read_pickle('../../work/d.pkl'); o=pd.read_pickle('../../work/o.pkl'); top,s100,s10=pickle.load(open('../../work/top.pkl','rb'))
I=['issue_protest','issue_fires','issue_credential','issue_economy','issue_mbg']
P=['W1','Int','W2','W3']
# out-of-sample: stratum = union of top-100 in all PRIOR periods
print('--- out of sample (prior-period stratum) ---')
tot={'b':0,'bs':0,'r':0,'rs':0}
for i,p in enumerate(P[1:],1):
    prior=set().union(*[set(top[q].index[:100]) for q in P[:i]])
    op=o[(o.period==p)]
    ob=op[op.multi]; 
    a=ob.account_hash.isin(prior)
    print(p,'prior stratum size',len(prior),'bundles',len(ob),'by prior stratum',a.sum(),f'{a.mean():.2f}',
          'replies to bundles',ob.nrep.sum(),'to stratum bundles',ob.nrep[a].sum(), f'{ob.nrep[a].sum()/max(1,ob.nrep.sum()):.2f}',
          'active accts in period',d[d.period==p].account_hash.nunique(),'prior stratum active',len(prior & set(d[d.period==p].account_hash)))
    tot['b']+=len(ob);tot['bs']+=a.sum();tot['r']+=ob.nrep.sum();tot['rs']+=ob.nrep[a].sum()
    # single
    os_=op[~op.multi]; a2=os_.account_hash.isin(prior)
    print('   single by stratum',f'{a2.mean():.2f}','replies share',f'{os_.nrep[a2].sum()/max(1,os_.nrep.sum()):.2f}')
print(tot)
# uptake: replies to multi-issue originals; count of root issues named, by stratum author (s100 in-sample)
rootiss=o.set_index('post_id')[I]
rep=d[(d.is_original_post==0)&(d.conversation_root_id.isin(o[o.multi].post_id))&(d.n>=1)].copy()
R=rootiss.loc[rep.conversation_root_id].values
rep['named']=(rep[I].values*R).sum(1)
rep['multi_any']=rep.n>=2
rep['s100']=rep.conversation_root_id.map(o.set_index('post_id').s100)
print(rep.groupby('s100').agg(n=('named','size'),one=('named',lambda x:(x<=1).mean()),two=('named',lambda x:(x>=2).mean()),anymulti=('multi_any','mean')))
print('roots',rep.groupby('s100').conversation_root_id.nunique())
