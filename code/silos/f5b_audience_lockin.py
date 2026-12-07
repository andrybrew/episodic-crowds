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
# Test A: within-author reach. For each original issue-labelled opening post with replies, repliers (distinct, excluding author) in LCC; share outside author's community; n distinct communities
reps=d[d.is_original_post==0][['conversation_root_id','account_hash']]
oo=o[(o.nrep>0)&o.account_hash.isin(cid)].copy()
rows=[]
g=reps.groupby('conversation_root_id').account_hash.apply(lambda x:set(x))
for _,p in oo.iterrows():
    rs=g.get(p.post_id,set())-{p.account_hash}; rs=[x for x in rs if x in cid]
    if not rs: continue
    ca=cid[p.account_hash]; out=np.mean([cid[x]!=ca for x in rs]); nc=len({cid[x] for x in rs})
    rows.append((p.account_hash,p.multi,len(rs),out,nc,p.account_hash in s100))
R=pd.DataFrame(rows,columns=['a','multi','nr','out','ncom','strat'])
print(R.groupby(['strat','multi']).agg(n=('out','size'),out=('out','mean'),nr=('nr','mean'),ncom=('ncom','mean')))
# within-author: authors with both types
both=R.groupby('a').multi.nunique(); A=R[R.a.isin(both[both==2].index)]
m=A.groupby(['a','multi']).out.mean().unstack()
diff=(m[True]-m[False]); print('authors with both',len(m),'mean out single',m[False].mean(),'bundle',m[True].mean(),'diff',diff.mean())
rng=np.random.default_rng(1); bs=[diff.sample(len(diff),replace=True,random_state=rng.integers(1e9)).mean() for _ in range(2000)]
print('CI',np.percentile(bs,[2.5,97.5]))
# per-reply-weighted alternative: regression-ish: mean out for posts with >=3 repliers
A3=A[A.nr>=3]; m3=A3.groupby(['a','multi']).out.mean().unstack().dropna(); print('>=3 repliers authors',len(m3),m3.mean().to_dict())
# Test B: agenda-driven uptake: replies naming exactly one of bundle's issues: P(took the bundle issue with highest same-day reply share)
d['day']=d.created_at_utc.str[:10]
dayshare=d[d.is_original_post==0].groupby('day')[I].sum()
B=o[o.multi].set_index('post_id')
rp=d[(d.is_original_post==0)&d.conversation_root_id.isin(B.index)].copy()
Rb=B.loc[rp.conversation_root_id,I].values.astype(bool); X=rp[I].values.astype(bool)
rp['named']=(Rb&X).sum(1)
one=rp[rp.named==1]
took_top=[];unif=[];prop=[]
for (_,row),rb,x in zip(one.iterrows(),Rb[(rp.named==1).values],X[(rp.named==1).values]):
    bi=[I[k] for k in range(5) if rb[k]]; sh=dayshare.loc[row.day,bi]; topi=sh.idxmax()
    took=[I[k] for k in range(5) if rb[k] and x[k]][0]
    took_top.append(took==topi); unif.append(1/len(bi)); prop.append(sh[topi]/sh.sum())
print('B: n',len(took_top),'took day-top issue',np.mean(took_top),'uniform',np.mean(unif),'prop-to-day-share',np.mean(prop))
json.dump({'reach':R.groupby(['strat','multi']).out.mean().reset_index().values.tolist(),'within_author':[len(m),float(m[False].mean()),float(m[True].mean()),float(diff.mean()),*map(float,np.percentile(bs,[2.5,97.5]))],
 'agenda':[len(took_top),float(np.mean(took_top)),float(np.mean(unif)),float(np.mean(prop))]},open('../../outputs/silos/mech2.json','w'))
