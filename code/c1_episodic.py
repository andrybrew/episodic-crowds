# Step 4: participation continuity, anchor turnover and issue loyalty (permutation nulls).
import pandas as pd, numpy as np, json, itertools, warnings
warnings.filterwarnings('ignore')
OUT = '../outputs/'
r = pd.read_pickle('cl.pkl'); ISS = ['Protest', 'Fires', 'Credential', 'Economy', 'MBG']
cur = set(json.load(open('actors.json'))['curators']); MED = set(json.load(open('actors.json'))['media'])
bins = [pd.Timestamp('2026-10-19'), pd.Timestamp('2026-11-02 23:59:59'), pd.Timestamp('2026-11-09 23:59:59'),
        pd.Timestamp('2026-11-14 23:59:59'), pd.Timestamp('2026-11-19 23:59:59')]
P = ['W1', 'Int', 'W2', 'W3']; r['wave'] = pd.cut(r.d, bins, labels=P).astype(str)
rng = np.random.default_rng(7); S = {}
# ---------- RQ1 continuity of participation
# unit = account x reply-tree engagement (removes bursts of replies inside one conversation)
e = r.groupby(['username', 'root']).agg(wave=('wave', 'first')).reset_index()
obs_acc = e.groupby('username').wave.nunique()
S['accounts'] = len(obs_acc); S['persist_share'] = float((obs_acc >= 2).mean())
S['persist_n'] = int((obs_acc >= 2).sum())
r['persist'] = r.username.map(obs_acc) >= 2
S['persist_post_share'] = float(r.persist.mean())
S['persist_reply_share'] = float(r[~r.main].persist.mean())
# null 1: tree-level wave labels shuffled across all account-tree engagements (keeps wave sizes and each account's number of conversations)
w = e.wave.values; u = e.username.values; nl = []
for _ in range(500): nl.append(pd.Series(rng.permutation(w)).groupby(u).nunique().ge(2).mean())
S['null_tree'] = [float(np.mean(nl)), *np.percentile(nl, [2.5, 97.5]).tolist()]
# null 2: shuffle whole trees between waves (a tree keeps all its participants), preserving the wave size in trees
tw = e.drop_duplicates('root').set_index('root').wave; roots = tw.index.values; nl2 = []
for _ in range(500):
    m = dict(zip(roots, rng.permutation(tw.values))); nl2.append(pd.Series(e.root.map(m).values).groupby(u).nunique().ge(2).mean())
S['null_treeshuffle'] = [float(np.mean(nl2)), *np.percentile(nl2, [2.5, 97.5]).tolist()]
# by activity level
k = e.groupby('username').size()
S['persist_by_trees'] = {f'{a}': [int((k == a).sum() if a < 5 else (k >= 5).sum()), float(obs_acc[(k == a) if a < 5 else (k >= 5)].ge(2).mean())] for a in [2, 3, 4, 5]}
nl_by = {a: [] for a in [2, 3, 4, 5]}
for _ in range(200):
    sim = pd.Series(rng.permutation(w)).groupby(u).nunique().ge(2)
    for a in nl_by: nl_by[a].append(sim[(k == a) if a < 5 else (k >= 5)].mean())
S['null_by_trees'] = {f'{a}': float(np.mean(v)) for a, v in nl_by.items()}
S['curator_periods'] = sorted([int(obs_acc.get(c, 0)) for c in cur])
S['media_persist'] = float(obs_acc.reindex(list(MED & set(obs_acc.index))).ge(2).mean())
# share of each wave's posts by accounts first seen in that wave
first = r.groupby('username').wave.agg(lambda x: min(x, key=P.index)); r['newcomer'] = r.username.map(first) == r.wave
S['newcomer_post_share'] = r.groupby('wave').newcomer.mean().reindex(P).round(3).to_dict()
# ---------- RQ2 anchor turnover
rep = r[r.in_reply_to_screen_name.notna() & (r.username != r.in_reply_to_screen_name)]
ind = rep.groupby(['wave', 'in_reply_to_screen_name']).username.nunique()
top = {wv: list(ind[wv].sort_values(ascending=False).head(10).index) for wv in P}
S['top10_overlap'] = {f'{a}-{b}': len(set(top[a]) & set(top[b])) for a, b in itertools.combinations(P, 2)}
allhubs = set().union(*top.values()); S['distinct_top10_hubs'] = len(allhubs)
S['hubs_in_all_periods'] = [h for h in allhubs if all(h in top[wv] for wv in P)]
S['hubs_in_one_period'] = int(sum(1 for h in allhubs if sum(h in top[wv] for wv in P) == 1))
conc = {}
for wv in P:
    x = ind[wv].sort_values(ascending=False); conc[wv] = dict(targets=len(x), top10_share=float(x.head(10).sum() / x.sum()),
        top10_curators=sum(h in cur for h in top[wv]), top10_media=sum(h in MED for h in top[wv]))
S['wave_concentration'] = conc
# rank stability: Spearman of distinct-replier counts for accounts receiving replies in consecutive periods
from scipy.stats import spearmanr
S['rank_corr'] = {}
for a, b in [('W1', 'Int'), ('Int', 'W2'), ('W2', 'W3'), ('W1', 'W2'), ('W1', 'W3')]:
    j = pd.concat([ind[a], ind[b]], axis=1, join='inner'); S['rank_corr'][f'{a}-{b}'] = [len(j), float(spearmanr(j.iloc[:, 0], j.iloc[:, 1])[0])]
# issue alignment of hubs with the period's dominant issue (hub's own posts in that period)
al = {}
rows = []
for wv in P:
    g = r[r.wave == wv]; dom = g[ISS].sum().idxmax(); hs = []
    for h in top[wv]:
        x = g[g.username == h][ISS].sum(); hs.append(x.idxmax() if x.sum() > 0 else 'none')
        rows.append(dict(period=wv, rank=len(hs), hub_type='curator' if h in cur else ('media' if h in MED else 'other'), hub_issue=hs[-1],
                         distinct_repliers=int(ind[wv][h]), periods_active=int(obs_acc.get(h, 0))))
    al[wv] = dict(dominant=dom, hubs_with_dominant=sum(x == dom for x in hs), hub_issues=pd.Series(hs).value_counts().to_dict())
S['hub_alignment'] = al
pd.DataFrame(rows).to_csv(OUT + 'C_hubs_by_period.csv', index=False)
# ---------- RQ3 issue loyalty of persistent accounts
lab = r[r.n_iss > 0]
aw = lab.groupby(['username', 'wave'])[ISS].sum(); prim = aw.idxmax(axis=1).rename('prim').reset_index()
multi = prim.groupby('username').filter(lambda x: len(x) >= 2)
def switch(df): return df.groupby('username').prim.nunique().gt(1).mean()
obs_sw = switch(multi); S['loyalty_accounts'] = int(multi.username.nunique()); S['switch_obs'] = float(obs_sw)
# null: permute primary issues among account-periods within the same period (keeps each period's issue mix)
nl = []
for _ in range(1000):
    t = multi.copy()
    for wv in P:
        ix = t.index[t.wave == wv]; t.loc[ix, 'prim'] = rng.permutation(t.loc[ix, 'prim'].values)
    nl.append(switch(t))
S['switch_null'] = [float(np.mean(nl)), *np.percentile(nl, [2.5, 97.5]).tolist()]; S['switch_p'] = float(np.mean(np.array(nl) <= obs_sw))
# transitions: from issue in earlier period to issue in later period (consecutive active periods)
tr = []
for uu, g in multi.groupby('username'):
    g = g.assign(o=g.wave.map(P.index)).sort_values('o'); v = g.prim.values
    tr += list(zip(v[:-1], v[1:]))
T = pd.crosstab(pd.Series([a for a, b in tr], name='from'), pd.Series([b for a, b in tr], name='to'))
T.to_csv(OUT + 'C_issue_transitions.csv'); S['transitions_n'] = len(tr); S['stay_share'] = float(np.mean([a == b for a, b in tr]))
# where do switchers go? share of switches that move to the next period's dominant issue
S['switch_to_dominant'] = float(np.mean([b == al[w2]['dominant'] for (a, b), w2 in zip(tr, [None] * len(tr)) if a != b])) if False else None
# curators' issue loyalty
S['curator_switch'] = {c: list(multi[multi.username == c].sort_values('wave', key=lambda s: s.map(P.index)).prim) for c in cur if c in set(multi.username)}
# ---------- engagement of persistent vs episodic accounts (original posts)
m = r[r.main & (r.actor == 'other')]
S['orig_posts_by_persisters_share'] = float(m.persist.mean())
S['median_likes'] = {'persist': float(m[m.persist].favorite_count.median()), 'episodic': float(m[~m.persist].favorite_count.median())}
print(json.dumps(S, indent=1, default=float)); print(T)
json.dump(S, open(OUT + 'C_episodic_summary.json', 'w'), indent=1, default=float)
r.to_pickle('cl_ep.pkl')
