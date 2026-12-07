import pandas as pd, numpy as np, networkx as nx, pickle, json
d=pd.read_pickle('../../work/d.pkl'); o=pd.read_pickle('../../work/o.pkl'); top,s100,_=pickle.load(open('../../work/top.pkl','rb'))
I=['issue_protest','issue_fires','issue_credential','issue_economy','issue_mbg']
r=d[d.reply_to_account_hash.notna()&(d.account_hash!=d.reply_to_account_hash)]
G=nx.Graph()
for (a,b),w in r.groupby(['account_hash','reply_to_account_hash']).size().items():
    G.add_edge(a,b,weight=G[a][b]['weight']+w if G.has_edge(a,b) else w)
H=G.subgraph(max(nx.connected_components(G),key=len)).copy()
allc=sorted(nx.community.louvain_communities(H,weight='weight',seed=1),key=len,reverse=True)
cid={n:i for i,s in enumerate(allc) for n in s}
u=d.groupby('account_hash')[I].sum()
dom={i:u.reindex(list(s)).fillna(0).sum().idxmax() for i,s in enumerate(allc)}
B=o[o.multi].set_index('post_id')
rep=d[(d.is_original_post==0)&d.conversation_root_id.isin(B.index)&(d[I].sum(axis=1)>=1)].copy()
rep['author']=rep.conversation_root_id.map(B.account_hash)
R=B.loc[rep.conversation_root_id,I].values.astype(bool); X=rep[I].values.astype(bool)
rep['named']=(R&X).sum(1); rep['two']=rep.named>=2
rep['same_com']=[ (a in cid and b in cid and cid[a]==cid[b]) for a,b in zip(rep.account_hash,rep.author)]
rep['in_lcc']=[a in cid and b in cid for a,b in zip(rep.account_hash,rep.author)]
rep['strat']=rep.author.isin(s100)
x=rep[rep.in_lcc]
print(x.groupby(['strat','same_com']).two.agg(['mean','size']))
print('all: same vs cross', x.groupby('same_com').two.agg(['mean','size']))
# silo-issue uptake: replies naming exactly one bundle issue; is it the author's community dominant issue (when that issue is in bundle)?
one=x[x.named==1].copy()
res=[];exp=[]
for _,row in one.iterrows():
    ci=dom[cid[row.author]]; bi=[k for k in I if B.loc[row.conversation_root_id,k]]
    if ci not in bi: continue
    took=[k for k in bi if row[k]][0]
    res.append(took==ci); exp.append(1/len(bi))
print('replies naming one bundle issue, bundle includes silo issue: n',len(res),'took silo issue',np.mean(res),'expected uniform',np.mean(exp))
json.dump({'two_by_samecom':x.groupby('same_com').two.agg(['mean','size']).reset_index().values.tolist(),'silo_take':[len(res),float(np.mean(res)),float(np.mean(exp))]},open('../../outputs/silos/mech.json','w'))
# day-based expectation
d['day']=d.created_at_utc.str[:10]
dr=d[(d.is_original_post==0)]
dayshare=dr.groupby('day')[I].sum()
one['day']=one.created_at_utc.str[:10]
res2=[];exp2=[]
for _,row in one.iterrows():
    ci=dom[cid[row.author]]; bi=[k for k in I if B.loc[row.conversation_root_id,k]]
    if ci not in bi: continue
    took=[k for k in bi if row[k]][0]
    sh=dayshare.loc[row.day,bi]; res2.append(took==ci); exp2.append(sh[ci]/sh.sum())
print('day-share expectation',np.mean(res2),np.mean(exp2))
# bootstrap by bundle for difference
one2=one.copy()
