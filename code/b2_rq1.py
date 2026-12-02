# Step 2: waves (Table I) and RQ1 bundling null models, from cl.pkl only.
import pandas as pd, numpy as np, itertools, json
OUT = '../outputs/'
r = pd.read_pickle('cl.pkl'); ISS = ['Protest', 'Fires', 'Credential', 'Economy', 'MBG']
day = r.d.dt.normalize()
print('daily posts'); print(r.groupby(day).size().to_string())
W = [('Pre-wave (20–26 Oct)', '2026-10-20', '2026-10-26'), ('Wave 1 (27 Oct–2 Nov)', '2026-10-27', '2026-11-02'), ('Interlude (3–9 Nov)', '2026-11-03', '2026-11-09'),
     ('Wave 2 (10–14 Nov)', '2026-11-10', '2026-11-14'), ('Wave 3 (15–19 Nov)', '2026-11-15', '2026-11-19')]
rows = []
for nm, a, b in W:
    g = r[(day >= a) & (day <= b)]
    rows.append(dict(phase=nm, posts=len(g), **{k: int(g[k].sum()) for k in ISS}, mbg_share=round(g.MBG.mean() * 100, 2)))
T1 = pd.DataFrame(rows); print(T1.to_string()); T1.to_csv(OUT + 'B_table1_waves.csv', index=False)
# ---- null models
X = r[ISS].values.astype(np.int8); codes, uniq = pd.factorize(r.root); ng = len(uniq)
def tany(Xp):
    o = np.zeros((ng, len(ISS)), dtype=np.int32); np.add.at(o, codes, Xp); return o > 0
def stats(T):
    return int((T.sum(1) >= 2).sum()), {f'{a}|{b}': int((T[:, i] & T[:, j]).sum()) for (i, a), (j, b) in itertools.combinations(enumerate(ISS), 2)}
om, op = stats(tany(X)); rng = np.random.default_rng(42); dv = day.values
idx = [np.where(dv == dd)[0] for dd in np.unique(dv)]
rg, rd = [], []; pg = {k: [] for k in op}; pdd = {k: [] for k in op}
for _ in range(1000):
    m, p = stats(tany(X[rng.permutation(len(X))])); rg.append(m); [pg[k].append(p[k]) for k in p]
    perm = np.arange(len(X))
    for ix in idx: perm[ix] = rng.permutation(ix)
    m, p = stats(tany(X[perm])); rd.append(m); [pdd[k].append(p[k]) for k in p]
size = np.bincount(codes)
P = X.mean(0)
exp_multi = 1 - np.prod(1 - P) - sum(P[i] * np.prod(np.delete(1 - P, i)) for i in range(5))
T = tany(X); tm = T.sum(1) >= 2
hm = np.zeros(ng, bool); np.logical_or.at(hm, codes, X.sum(1) >= 2)
S = dict(n=len(r), trees=ng, singleton=int((size == 1).sum()), observed_multi=om, multi_share=om / ng,
         null_global_mean=float(np.mean(rg)), null_global_ci=np.percentile(rg, [2.5, 97.5]).tolist(), p_global=float(np.mean(np.array(rg) <= om)),
         null_day_mean=float(np.mean(rd)), null_day_ci=np.percentile(rd, [2.5, 97.5]).tolist(), p_day=float(np.mean(np.array(rd) <= om)),
         post_multi_obs=float((X.sum(1) >= 2).mean()), post_multi_indep=float(exp_multi),
         multi_trees_with_multi_post=int((tm & hm).sum()), multi_trees_conversational_only=int((tm & ~hm).sum()),
         main_multi_rate=float(r[r.main].multi.mean()), reply_multi_rate=float(r[~r.main].multi.mean()))
rows = []
for (i, a), (j, b) in itertools.combinations(enumerate(ISS), 2):
    k = f'{a}|{b}'; lift = (X[:, i] & X[:, j]).mean() / (P[i] * P[j])
    rows.append(dict(pair=k, trees_obs=op[k], null_global=np.mean(pg[k]), null_day=np.mean(pdd[k]), ratio_day=op[k] / np.mean(pdd[k]),
                     p_le_day=np.mean(np.array(pdd[k]) <= op[k]), p_ge_day=np.mean(np.array(pdd[k]) >= op[k]),
                     post_both=int((X[:, i] & X[:, j]).sum()), lift=lift))
PT = pd.DataFrame(rows); print(json.dumps(S, indent=1, default=float)); print(PT.round(3).to_string())
PT.to_csv(OUT + 'B_rq1_pairs.csv', index=False); json.dump(S, open(OUT + 'B_rq1_summary.json', 'w'), indent=1, default=float)
# tree multi-issue share by tree size
ts = pd.Series(size); tmS = pd.Series(tm)
print('multi share size1', tmS[ts == 1].mean().round(3), 'size>=5', tmS[ts >= 5].mean().round(3))
