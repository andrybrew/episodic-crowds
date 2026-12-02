# Step 8. Robustness: burstiness-preserving null (RQ1), anchor-rotation nulls (RQ2),
# propensity-preserving null and agenda-following test (RQ3), exclusions, out-of-sample curators.
import pandas as pd, numpy as np, json, itertools, re, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
OUT = '../outputs/'
r = pd.read_pickle('cl_ep.pkl'); ISS = ['Protest', 'Fires', 'Credential', 'Economy', 'MBG']; P = ['W1', 'Int', 'W2', 'W3']
A = json.load(open('actors.json')); CUR = set(A['curators']); MED = set(A['media'])
rng = np.random.default_rng(11); S = {}
T0 = pd.Timestamp('2026-10-20'); NDAY = 31
r['dayi'] = (r.d.dt.normalize() - T0).dt.days
edges_day = [0, 14, 21, 26, 31]   # W1 0-13, Int 14-20, W2 21-25, W3 26-30
def per(d): return np.searchsorted(edges_day[1:], d, side='right')
# ---- exclusion sets
txt = (r.full_text.fillna('') + ' ' + r.hashtags.astype(str)).str.lower()
cn = set(r[txt.str.contains(r'ditunggangi|adudomba|adu domba|polisibersamamasyarakat|antek asing')].username)
# copy-paste clusters: original posts with identical normalized first 12 words (>=8 words) by >=3 accounts (first 6 accounts per cluster)
m = r[r.main].copy()
def norm(t): t = re.sub(r'http\S+|@\w+|#\w+', '', t); t = re.sub(r'[^a-z ]', '', t); return ' '.join(t.split()[:12])
m['k'] = m.own.map(norm); m = m[m.k.str.split().str.len() >= 8]
cp = m.groupby('k').agg(accounts=('username', 'nunique'), users=('username', lambda x: list(x.unique())[:6]))
coord = set(u for x in cp[cp.accounts >= 3].users for u in x)
S['excl_counter_narrative_accounts'] = len(cn); S['excl_copypasta_accounts'] = len(coord)
EXCL = cn | coord
def engagements(df):
    return df.sort_values('d').groupby(['username', 'root']).agg(day=('dayi', 'first')).reset_index()
def rq1(df, nperm=300, tag=''):
    e = engagements(df); e['p'] = per(e.day.values); u = e.username.values
    obs = pd.Series(e.p.values).groupby(u).nunique().ge(2).mean()
    # engagement null (as in paper): permute period labels across engagements
    n1 = [pd.Series(rng.permutation(e.p.values)).groupby(u).nunique().ge(2).mean() for _ in range(nperm)]
    # burstiness-preserving null: shift all of an account's engagement days by one random circular offset
    accs, inv = np.unique(u, return_inverse=True); n2 = []
    for _ in range(nperm):
        off = rng.integers(0, NDAY, len(accs))[inv]; d2 = (e.day.values + off) % NDAY
        n2.append(pd.Series(per(d2)).groupby(u).nunique().ge(2).mean())
    q = lambda v: [float(np.mean(v)), *np.percentile(v, [2.5, 97.5]).tolist()]
    return dict(accounts=int(len(accs)), obs=float(obs), null_engagement=q(n1), null_burst=q(n2),
                p_burst_le=float(np.mean(np.array(n2) <= obs)))
S['rq1_main'] = rq1(r)
S['rq1_excl'] = rq1(r[~r.username.isin(EXCL)])
S['rq1_drop_nov19'] = rq1(r[r.dayi < 30])
# multi-engagement accounts only (single-engagement accounts cannot persist under any model)
e = engagements(r); multi_acc = set(e.username.value_counts()[lambda x: x >= 2].index)
S['rq1_multi_only'] = rq1(r[r.username.isin(multi_acc)])
# equal-length 5-day windows Oct 26-Nov 19: persistence between adjacent windows, crossing vs not crossing a wave boundary
e = engagements(r); e = e[e.day >= 6]; e['win'] = (e.day - 6) // 5
act = e.groupby('win').username.apply(set)
wins = sorted(act.index); adj = []
for a, b in zip(wins[:-1], wins[1:]):
    sa, sb = act[a], act[b]; adj.append(dict(win=f'{a}-{b}', jaccard=len(sa & sb) / len(sa | sb), retained=len(sa & sb) / len(sa)))
S['equal_windows_adjacent'] = adj
# day-retention regression with standard errors clustered on both days (two-way via sum of one-way minus... use first-day clusters)
D = pd.read_csv(OUT + 'C_day_retention_pairs.csv')
fit = smf.ols('ret ~ C(lag) + same', D).fit(cov_type='cluster', cov_kwds={'groups': D['d1'] if 'd1' in D else D.iloc[:, 0]})
S['day_retention_clustered'] = dict(coef=float(fit.params['same[T.True]']), ci=fit.conf_int().loc['same[T.True]'].tolist(), p=float(fit.pvalues['same[T.True]']))
# ---- RQ2 anchor rotation nulls
rep = r[r.in_reply_to_screen_name.notna() & (r.username != r.in_reply_to_screen_name)]
pairs = rep.groupby(['wave', 'in_reply_to_screen_name', 'username']).size().reset_index()[['wave', 'in_reply_to_screen_name', 'username']]
pairs.columns = ['wave', 'tgt', 'src']
def tops(pr, k):
    c = pr.groupby(['wave', 'tgt']).src.nunique()
    return {w: set(c[w].sort_values(ascending=False).head(k).index) if w in c.index.get_level_values(0) else set() for w in P}
def rot_stats(t):
    ov = np.mean([len(t[a] & t[b]) for a, b in zip(P[:-1], P[1:])]); allh = set().union(*t.values())
    single = sum(1 for h in allh if sum(h in t[w] for w in P) == 1)
    return ov, len(allh), single
S['rq2'] = {}
for k in [5, 10, 20, 50]:
    ov, nh, sg = rot_stats(tops(pairs, k))
    # null A: permute period labels of replier-target pairs (keeps each period's number of pairs): stable audiences
    nA = [rot_stats(tops(pairs.assign(wave=rng.permutation(pairs.wave.values)), k)) for _ in range(100)]
    # benchmark B: split each period's pairs into two random halves; overlap of top-k between halves (sampling noise ceiling)
    hb = []
    for _ in range(100):
        o = []
        for w in P:
            g = pairs[pairs.wave == w]; m = rng.random(len(g)) < 0.5
            c1 = g[m].groupby('tgt').src.nunique().sort_values(ascending=False).head(k); c2 = g[~m].groupby('tgt').src.nunique().sort_values(ascending=False).head(k)
            o.append(len(set(c1.index) & set(c2.index)))
        hb.append(np.mean(o))
    S['rq2'][k] = dict(obs_adjacent_overlap=float(ov), obs_distinct=nh, obs_single_period=sg, obs_single_share=sg / nh,
                       null_adjacent_overlap=[float(np.mean([x[0] for x in nA])), *np.percentile([x[0] for x in nA], [2.5, 97.5]).tolist()],
                       null_single_share=float(np.mean([x[2] / x[1] for x in nA])),
                       splithalf_overlap=float(np.mean(hb)))
# out-of-sample curators: top-10 non-institutional anchors of Wave 1 only
c1 = pairs[pairs.wave == 'W1'].groupby('tgt').src.nunique().sort_values(ascending=False)
inst_media = MED
# reuse institutional exclusion as in b1: accounts flagged institutional are not stored; approximate with media list + names containing official markers
offi = r.groupby('username').agg(dn=('display_name', 'first'), desc=('user_description', 'first'))
s = (offi.index.to_series() + ' ' + offi.dn.fillna('') + ' ' + offi.desc.fillna('')).str.lower()
inst = set(offi.index[s.str.contains(r'humas|\bpolri|\bpolda|\bpolres|kemen|kementerian|pemprov|pemkab|pemkot|\bbnpb|\bbpbd|setneg|setkab|\btni\b|\bdpr\b|\bdprd|bupati|gubernur|akun resmi|official account|\bberita|\bnews\b|\bmedia\b|portal|redaksi|\btv\b|radio|kantor berita|universitas|\bpartai')]) | MED
w1cur = [h for h in c1.index if h not in inst][:10]
later = {w: pairs[pairs.wave == w].groupby('tgt').src.nunique().rank(ascending=False, method='min') for w in P[1:]}
S['w1_curators'] = dict(n=len(w1cur), overlap_with_fullcycle_curators=len(set(w1cur) & CUR),
    top10_later={w: int(sum(later[w].get(h, 1e9) <= 10 for h in w1cur)) for w in P[1:]},
    top50_later={w: int(sum(later[w].get(h, 1e9) <= 50 for h in w1cur)) for w in P[1:]},
    replied_later={w: int(sum(h in later[w].index for h in w1cur)) for w in P[1:]},
    posting_later={w: int(sum(((r.username == h) & (r.wave == w)).any() for h in w1cur)) for w in P[1:]})
# ---- RQ3
lab = r[r.n_iss > 0]
def rq3(lab, minpost=1, nperm=500):
    aw = lab.groupby(['username', 'wave'])[ISS].sum()
    aw = aw[aw.sum(1) >= minpost]
    prim = aw.idxmax(axis=1).rename('prim').reset_index()
    multi = prim.groupby('username').filter(lambda x: len(x) >= 2)
    keep = set(multi.username); obs = multi.groupby('username').prim.nunique().gt(1).mean()
    # null 1 (paper): permute primary issues within period
    n1 = []
    for _ in range(nperm):
        t = multi.copy()
        for w in P:
            ix = t.index[t.wave == w]; t.loc[ix, 'prim'] = rng.permutation(t.loc[ix, 'prim'].values)
        n1.append(t.groupby('username').prim.nunique().gt(1).mean())
    # null 2 (propensity-preserving): within each account, permute period labels across its own labelled posts
    L = lab[lab.username.isin(keep)][['username', 'wave'] + ISS].reset_index(drop=True)
    L = L.sort_values('username').reset_index(drop=True); grp = L.username.values
    starts = np.r_[0, np.flatnonzero(grp[1:] != grp[:-1]) + 1, len(grp)]
    n2 = []
    for _ in range(nperm):
        wv = L.wave.values.copy()
        for a, b in zip(starts[:-1], starts[1:]): wv[a:b] = rng.permutation(wv[a:b])
        aw2 = L.assign(wave=wv).groupby(['username', 'wave'])[ISS].sum(); aw2 = aw2[aw2.sum(1) >= minpost]
        p2 = aw2.idxmax(axis=1).rename('prim').reset_index()
        p2 = p2.groupby('username').filter(lambda x: len(x) >= 2)
        n2.append(p2.groupby('username').prim.nunique().gt(1).mean())
    q = lambda v: [float(np.mean(v)), *np.percentile(v, [2.5, 97.5]).tolist()]
    return dict(accounts=len(keep), obs=float(obs), null_period=q(n1), null_propensity=q(n2),
                p_prop_ge=float(np.mean(np.array(n2) >= obs)), p_prop_le=float(np.mean(np.array(n2) <= obs))), multi
S['rq3_main'], multi = rq3(lab)
S['rq3_min2'], _ = rq3(lab, minpost=2, nperm=300)
S['rq3_excl'], _ = rq3(lab[~lab.username.isin(EXCL)], nperm=300)
# agenda-following: among switches, share moving to the destination period's dominant issue vs that issue's share of labelled posts there
dom = {w: r[r.wave == w][ISS].sum().idxmax() for w in P}; shr = {w: (r[r.wave == w][ISS].sum() / r[r.wave == w][ISS].sum().sum()).to_dict() for w in P}
sw = []
for uu, g in multi.groupby('username'):
    g = g.assign(o=g.wave.map(P.index)).sort_values('o')
    for (a, wa), (b, wb) in zip(g[['prim', 'wave']].values[:-1], g[['prim', 'wave']].values[1:]):
        if a != b:
            base = shr[wb][dom[wb]] / (1 - shr[wb][a]) if dom[wb] != a else np.nan
            sw.append(dict(to_dom=b == dom[wb], base=base, from_dom=a == dom[wb]))
sw = pd.DataFrame(sw); x = sw[~sw.from_dom]
S['agenda_following'] = dict(switches=len(sw), eligible=len(x), share_to_dominant=float(x.to_dom.mean()), expected=float(x.base.mean()), dominant=dom)
print(json.dumps(S, indent=1, default=float))
json.dump(S, open(OUT + 'D_robustness_summary.json', 'w'), indent=1, default=float)
