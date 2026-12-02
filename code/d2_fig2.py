# Step 9. Figure 2: observed continuity against null models for participants, anchors and issues.
import pandas as pd, numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = '../outputs/'; FIG = OUT + 'figures/'
r = pd.read_pickle('cl_ep.pkl'); D = json.load(open(OUT + 'D_robustness_summary.json')); C = json.load(open(OUT + 'C_episodic_summary.json'))
rng = np.random.default_rng(5)
T0 = pd.Timestamp('2026-10-20'); r['dayi'] = (r.d.dt.normalize() - T0).dt.days; E = [14, 21, 26]
per = lambda d: np.searchsorted(E, d, side='right')
e = r.sort_values('d').groupby(['username', 'root']).agg(day=('dayi', 'first')).reset_index(); u = e.username.values
k = e.groupby('username').size(); obs = pd.Series(per(e.day.values)).groupby(u).nunique().ge(2)
grp = {a: (k == a) if a < 5 else (k >= 5) for a in [2, 3, 4, 5]}
accs, inv = np.unique(u, return_inverse=True); nb = {a: [] for a in grp}
for _ in range(300):
    off = rng.integers(0, 31, len(accs))[inv]; sim = pd.Series(per((e.day.values + off) % 31)).groupby(u).nunique().ge(2)
    for a in grp: nb[a].append(sim[grp[a]].mean())
res = {a: dict(n=int(grp[a].sum()), obs=float(obs[grp[a]].mean()), burst=float(np.mean(nb[a])), eng=C['null_by_trees'][str(a)]) for a in grp}
D['rq1_by_activity'] = res; json.dump(D, open(OUT + 'D_robustness_summary.json', 'w'), indent=1, default=float); print(res)
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.9), gridspec_kw={'width_ratios': [1.45, 1.1, 0.9]})
x = np.arange(4); w = 0.27; lab = ['2', '3', '4', '5+']
ax[0].bar(x - w, [res[a]['obs'] for a in grp], w, color='#3b5b92', label='Observed')
ax[0].bar(x, [res[a]['burst'] for a in grp], w, color='#8fa8cf', label='Rhythm null')
ax[0].bar(x + w, [res[a]['eng'] for a in grp], w, color='0.78', label='Engagement null')
ax[0].set_xticks(x); ax[0].set_xticklabels([f'{l}\n(n={res[a]["n"]:,})' for l, a in zip(lab, grp)], fontsize=7)
ax[0].set_xlabel('Conversations joined', fontsize=8); ax[0].set_ylabel('Share active in 2+ periods', fontsize=8); ax[0].set_ylim(0, 1.3); ax[0].set_yticks([0, .25, .5, .75, 1])
ax[0].legend(frameon=False, fontsize=6.6, loc='upper left', ncol=2); ax[0].set_title('A. Posting accounts', fontsize=9, loc='left')
ks = ['5', '10', '20', '50']; xx = np.arange(4)
ob = [D['rq2'][q]['obs_adjacent_overlap'] / int(q) for q in ks]; nl = [D['rq2'][q]['null_adjacent_overlap'][0] / int(q) for q in ks]; sh = [D['rq2'][q]['splithalf_overlap'] / int(q) for q in ks]
ax[1].bar(xx - w, ob, w, color='#c8553d', label='Observed'); ax[1].bar(xx, nl, w, color='#e3a08f', label='Stable-audience null'); ax[1].bar(xx + w, sh, w, color='0.78', label='Split-half')
ax[1].set_xticks(xx); ax[1].set_xticklabels([f'Top {q}' for q in ks], fontsize=7); ax[1].set_ylim(0, 1.15); ax[1].set_ylabel('Share of anchors shared by\nadjacent periods', fontsize=8)
ax[1].legend(frameon=False, fontsize=6.6, loc='upper left'); ax[1].set_title('B. Anchors', fontsize=9, loc='left')
R = D['rq3_main']; vals = [R['obs'], R['null_propensity'][0], R['null_period'][0]]; cols = ['#6a994e', '#a7c796', '0.78']
ax[2].bar([0, 1, 2], vals, 0.6, color=cols)
for i, q in [(1, R['null_propensity']), (2, R['null_period'])]: ax[2].errorbar([i], [q[0]], yerr=[[q[0] - q[1]], [q[2] - q[0]]], color='0.3', capsize=2)
ax[2].set_xticks([0, 1, 2]); ax[2].set_xticklabels(['Observed', 'Propensity\nnull', 'Period\nnull'], fontsize=7); ax[2].set_ylim(0, 1)
ax[2].set_ylabel('Share switching primary issue', fontsize=8); ax[2].set_title(f"C. Issues (n={R['accounts']})", fontsize=9, loc='left')
for a in ax: a.tick_params(labelsize=7); a.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(FIG + 'c_fig2_continuity_loyalty.png', dpi=300); plt.close()
