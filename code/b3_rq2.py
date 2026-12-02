# Step 3: reply network, communities, assortativity (RQ2) and Table II descriptives.
import pandas as pd, numpy as np, networkx as nx, json, pickle
OUT = '../outputs/'
r = pd.read_pickle('cl.pkl'); ISS = ['Protest', 'Fires', 'Credential', 'Economy', 'MBG']
A = json.load(open('actors.json')); CUR = set(A['curators'])
rep = r[r.in_reply_to_screen_name.notna() & (r.username != r.in_reply_to_screen_name)]
G = nx.Graph()
for (a, b), w in rep.groupby(['username', 'in_reply_to_screen_name']).size().items():
    if G.has_edge(a, b): G[a][b]['weight'] += w
    else: G.add_edge(a, b, weight=w)
H = G.subgraph(max(nx.connected_components(G), key=len)).copy()
com = sorted(nx.community.louvain_communities(H, weight='weight', seed=1), key=len, reverse=True)
mod = nx.community.modularity(H, com, weight='weight')
S = dict(nodes=G.number_of_nodes(), edges=G.number_of_edges(), lcc=H.number_of_nodes(), n_comm=len(com), modularity=mod)
u = r.groupby('username')[ISS].sum(); up = u.idxmax(axis=1).where(u.sum(1) > 0, 'None')
rows = []
for i, s in enumerate(com[:12]):
    sub = u.reindex(list(s)).fillna(0).sum(); hub = max(s, key=lambda x: H.degree(x, weight='weight'))
    rows.append(dict(comm=i, size=len(s), hub_is_curator=hub in CUR, curators=len(CUR & s), **{k: int(v) for k, v in sub.items()},
                     top_issue=sub.idxmax(), purity=round(sub.max() / max(sub.sum(), 1), 3)))
C = pd.DataFrame(rows); print(C.to_string()); C.to_csv(OUT + 'B_rq2_communities.csv', index=False)
nx.set_node_attributes(H, {n: up.get(n, 'None') for n in H}, 'pi')
Hs = H.subgraph([n for n in H if H.nodes[n]['pi'] != 'None'])
obs = nx.attribute_assortativity_coefficient(Hs, 'pi')
rng = np.random.default_rng(0); labs = [Hs.nodes[n]['pi'] for n in Hs]; vals = []
for _ in range(200):
    nx.set_node_attributes(Hs, dict(zip(Hs.nodes, rng.permutation(labs))), 'pp'); vals.append(nx.attribute_assortativity_coefficient(Hs, 'pp'))
S.update(assort=obs, assort_n=Hs.number_of_nodes(), null_mean=float(np.mean(vals)), null_ci=np.percentile(vals, [2.5, 97.5]).tolist(),
         top8_accounts=int(sum(len(s) for s in com[:8])))
# where do curators sit: community of each curator, and share of their repliers inside own community
cm = {n: i for i, s in enumerate(com) for n in s}
S['curator_comm'] = {c: cm.get(c) for c in A['curators']}
# Table II descriptives (original posts)
m = r[r.main].copy(); m['lpf'] = m.favorite_count / m.user_followers_count.clip(lower=1) * 1000
T2 = m.groupby('actor').agg(accounts=('username', 'nunique'), posts=('tweet_id', 'size'), fol=('user_followers_count', 'median'),
                            likes=('favorite_count', 'median'), views=('view_count', 'median'), lpf=('lpf', 'median'))
print(T2.to_string()); T2.to_csv(OUT + 'B_table2_desc.csv')
top_media = m[m.actor == 'media'].username.value_counts().head(3).to_dict(); S['top_media_posts'] = top_media
cf = r.groupby('username').user_followers_count.max(); S['curator_fol_range'] = [int(cf[list(CUR)].min()), int(cf[list(CUR)].max())]
print(json.dumps(S, indent=1, default=float)); json.dump(S, open(OUT + 'B_rq2_summary.json', 'w'), indent=1, default=float)
pickle.dump((H, com), open('net.pkl', 'wb'))
