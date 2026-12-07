import pandas as pd, numpy as np, networkx as nx, pickle, json
d=pd.read_pickle('../../work/d.pkl'); top,s100,s10=pickle.load(open('../../work/top.pkl','rb'))
I=['issue_protest','issue_fires','issue_credential','issue_economy','issue_mbg']
sz=d.groupby('conversation_root_id').size(); print('conv trees',(sz>1).sum(),'trees',len(sz))
r=d[d.reply_to_account_hash.notna()&(d.account_hash!=d.reply_to_account_hash)]
G=nx.Graph()
for (a,b),w in r.groupby(['account_hash','reply_to_account_hash']).size().items():
    G.add_edge(a,b,weight=G[a][b]['weight']+w if G.has_edge(a,b) else w)
H=G.subgraph(max(nx.connected_components(G),key=len)).copy()
u=d.groupby('account_hash')[I].sum(); lab=u[u.sum(1)>0].idxmax(1)
nx.set_node_attributes(H,{n:lab.get(n,'none') for n in H},'iss')
Hl=H.subgraph([n for n in H if lab.get(n) is not None])
print('assort',nx.attribute_assortativity_coefficient(Hl,'iss'))
allc=sorted(nx.community.louvain_communities(H,weight='weight',seed=1),key=len,reverse=True)
cid={n:i for i,s in enumerate(allc) for n in s}
dom={}
for i,s in enumerate(allc):
    c=u.reindex(list(s)).fillna(0).sum(); dom[i]=c.idxmax() if c.sum()>0 else None
def match(nodes):
    m=[lab[n]==dom[cid[n]] for n in nodes if n in lab.index and n in cid and dom[cid[n]]]
    return np.mean(m),len(m)
print('stratum primary issue = community dominant',match(s100&set(H)),'all',match(list(H)))
# stratum communities count
print('communities hosting stratum',len({cid[n] for n in s100 if n in cid}))
# stratum share of within-community replies received? stratum = top in own community?
