# Day-to-day participant overlap (boundary test) and figures for the episodic-publics paper.
import pandas as pd, numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
OUT = '../outputs/'; FIG = OUT + 'figures/'
r = pd.read_pickle('cl_ep.pkl'); P = ['W1', 'Int', 'W2', 'W3']; ISS = ['Protest', 'Fires', 'Credential', 'Economy', 'MBG']
S = json.load(open(OUT + 'C_episodic_summary.json'))
r['day'] = r.d.dt.normalize(); days = pd.date_range('2026-10-27', '2026-11-19')
acc = {d: set(r[r.day == d].username) for d in days}
wave_of = dict(zip(r.day, r.wave))
rows = []
for i, a in enumerate(days):
    for b in days[i + 1:]:
        lag = (b - a).days
        if lag > 6: continue
        A, B = acc[a], acc[b]
        if len(A) < 50 or len(B) < 50: continue
        rows.append(dict(a=a, b=b, lag=lag, same=wave_of[a] == wave_of[b], j=len(A & B) / len(A | B), ret=len(A & B) / len(A)))
D = pd.DataFrame(rows)
g = D.groupby(['lag', 'same']).ret.agg(['mean', 'size']).unstack(); print(g.round(4))
# regression: retention ~ lag + same-period
import statsmodels.formula.api as smf
mod = smf.ols('ret ~ C(lag) + same', D).fit(cov_type='HC1'); print(mod.params['same[T.True]'], mod.conf_int().loc['same[T.True]'].tolist(), mod.pvalues['same[T.True]'])
S['day_retention_same_vs_cross'] = dict(coef=float(mod.params['same[T.True]']), ci=mod.conf_int().loc['same[T.True]'].tolist(), p=float(mod.pvalues['same[T.True]']),
    lag1_same=float(D[(D.lag == 1) & D.same].ret.mean()), lag1_cross=float(D[(D.lag == 1) & ~D.same].ret.mean()), pairs=len(D))
json.dump(S, open(OUT + 'C_episodic_summary.json', 'w'), indent=1, default=float)
D.to_csv(OUT + 'C_day_retention_pairs.csv', index=False)
col = ['#3b5b92', '#c8553d', '#6a994e', '#8d6a9f', '#e0a030']
lab = {'Protest': 'Street protest', 'Fires': 'Forest fires', 'Credential': 'Credential dispute', 'Economy': 'Economy/Danantara', 'MBG': 'MBG'}
# Fig 1: daily volume with accounts first seen that day
d = r[r.day.isin(days)]
first = r.groupby('username').day.min(); d = d.assign(new=d.username.map(first) == d.day)
vol = d.groupby('day').agg(posts=('tweet_id', 'size'), accounts=('username', 'nunique'))
newacc = d[d.new].groupby('day').username.nunique()
fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True, gridspec_kw={'height_ratios': [1.3, 1]})
iv = d.groupby('day')[ISS].sum()
for i, k in enumerate(ISS): ax[0].plot(iv.index, iv[k], color=col[i], lw=1.6, label=lab[k])
ax[0].set_ylabel('Issue-labeled posts'); ax[0].legend(frameon=False, fontsize=7.2, ncol=5, loc='lower left', bbox_to_anchor=(0, 1.0))
ax[1].bar(vol.index, vol.accounts, color='0.8', label='Active accounts')
ax[1].bar(newacc.index, newacc.reindex(vol.index).fillna(0), color='#3b5b92', label='of which first seen that day')
ax[1].set_ylabel('Accounts'); ax[1].legend(frameon=False, fontsize=7.2, loc='upper left')
for a in ax:
    for s0, s1 in [('2026-10-27', '2026-11-03'), ('2026-11-10', '2026-11-15'), ('2026-11-15', '2026-11-20')]:
        a.axvspan(pd.Timestamp(s0) - pd.Timedelta('12h'), pd.Timestamp(s1) - pd.Timedelta('12h'), color='0.95', zorder=0)
for x, t in [('2026-10-30', 'Wave 1'), ('2026-11-06', 'Interlude'), ('2026-11-12', 'Wave 2'), ('2026-11-17', 'Wave 3')]:
    ax[0].text(pd.Timestamp(x), ax[0].get_ylim()[1] * 0.92, t, ha='center', fontsize=7.5, color='0.35')
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG + 'c_fig1_volume_newcomers.png', dpi=300); plt.close()
# Fig 2: persistence observed vs null by activity level
pb = S['persist_by_trees']; nb = S['null_by_trees']; ks = ['2', '3', '4', '5']; xl = ['2', '3', '4', '5+']
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={'width_ratios': [1.4, 1]})
x = np.arange(4)
ax[0].bar(x - 0.18, [pb[k][1] for k in ks], 0.36, color='#3b5b92', label='Observed')
ax[0].bar(x + 0.18, [nb[k] for k in ks], 0.36, color='0.75', label='Null (wave labels shuffled)')
ax[0].set_xticks(x); ax[0].set_xticklabels([f'{a}\n(n={pb[k][0]:,})' for a, k in zip(xl, ks)], fontsize=7.5)
ax[0].set_xlabel('Conversations joined by the account'); ax[0].set_ylabel('Share active in 2+ periods'); ax[0].set_ylim(0, 1.25); ax[0].set_yticks([0, .2, .4, .6, .8, 1]); ax[0].legend(frameon=False, fontsize=7.2, loc='upper left', ncol=2)
ax[0].set_title('A. Participation continuity', fontsize=9, loc='left')
ob, nm = S['switch_obs'], S['switch_null']
ax[1].bar([0], [ob], color='#c8553d', width=0.5); ax[1].bar([1], [nm[0]], color='0.75', width=0.5)
ax[1].errorbar([1], [nm[0]], yerr=[[nm[0] - nm[1]], [nm[2] - nm[0]]], color='0.3', capsize=3)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(['Observed', 'Null'], fontsize=8); ax[1].set_ylim(0, 1.05)
ax[1].set_ylabel('Share switching primary issue'); ax[1].set_title(f"B. Issue switching (n={S['loyalty_accounts']})", fontsize=9, loc='left')
fig.tight_layout(); fig.savefig(FIG + 'c_fig2_continuity_loyalty.png', dpi=300); plt.close()
# Fig 3: hub rotation chart
H = pd.read_csv(OUT + 'C_hubs_by_period.csv')
hubs = list(dict.fromkeys(H.sort_values(['period', 'rank'], key=lambda s: s.map(P.index) if s.name == 'period' else s).assign(k=lambda t: t.period.map(P.index)).sort_values(['k', 'rank'])['rank'].index))
H['hid'] = H.groupby(['period', 'rank']).ngroup()
# identify accounts anonymously by first appearance order
key = []
order = H.assign(k=H.period.map(P.index)).sort_values(['k', 'rank'])
pd_ = pd.read_csv(OUT + 'C_hubs_by_period.csv')
r2 = r[r.in_reply_to_screen_name.notna() & (r.username != r.in_reply_to_screen_name)]
ind = r2.groupby(['wave', 'in_reply_to_screen_name']).username.nunique()
names = []
for wv in P: names += list(ind[wv].sort_values(ascending=False).head(10).index)
uniq = list(dict.fromkeys(names)); cur = set(json.load(open('actors.json'))['curators']); med = set(json.load(open('actors.json'))['media'])
issc = {'Protest': col[0], 'Fires': col[1], 'Credential': col[2], 'Economy': col[3], 'MBG': col[4], 'none': '0.7'}
fig, ax = plt.subplots(figsize=(7.2, 6.2))
for j, wv in enumerate(P):
    top = list(ind[wv].sort_values(ascending=False).head(10).index)
    g = r[r.wave == wv]
    for rk, h in enumerate(top):
        y = uniq.index(h); x_ = g[g.username == h][ISS].sum(); iss = x_.idxmax() if x_.sum() > 0 else 'none'
        mk = 'o' if h in cur else ('s' if h in med else 'D')
        ax.scatter(j, y, s=30 + 220 * (10 - rk) / 10, color=issc[iss], marker=mk, edgecolor='black' if h in cur else 'none', linewidth=0.8, zorder=3)
for y, h in enumerate(uniq):
    js = [j for j, wv in enumerate(P) if h in list(ind[wv].sort_values(ascending=False).head(10).index)]
    if len(js) > 1: ax.plot(js, [y] * len(js), color='0.75', lw=1, zorder=1)
ax.set_xticks(range(4)); ax.set_xticklabels(['Wave 1', 'Interlude', 'Wave 2', 'Wave 3']); ax.set_xlim(-0.5, 3.5)
ax.set_yticks(range(len(uniq))); ax.set_yticklabels([('C' if h in cur else ('M' if h in med else 'A')) + f'{i+1}' for i, h in enumerate(uniq)], fontsize=6.5)
ax.invert_yaxis(); ax.set_ylabel('Top-10 reply anchors (anonymized; C = curator, M = news medium, A = other)')
from matplotlib.lines import Line2D
leg = [Line2D([], [], marker='o', ls='', color=issc[k], label=lab.get(k, 'No issue label')) for k in ['Protest', 'Fires', 'Credential', 'Economy']] + \
      [Line2D([], [], marker='o', ls='', mfc='white', mec='black', label='Curator'), Line2D([], [], marker='s', ls='', color='0.5', label='News medium'), Line2D([], [], marker='D', ls='', color='0.5', label='Other account')]
ax.legend(handles=leg, frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))
ax.spines['left'].set_visible(False)
fig.tight_layout(); fig.savefig(FIG + 'c_fig3_anchor_rotation.png', dpi=300); plt.close()
# Fig 4: transition heatmap
T = pd.read_csv(OUT + 'C_issue_transitions.csv', index_col=0)
T = T.reindex(index=['Protest', 'Fires', 'Credential', 'Economy'], columns=['Protest', 'Fires', 'Credential', 'Economy', 'MBG']).fillna(0)
Tr = T.div(T.sum(1), axis=0)
fig, ax = plt.subplots(figsize=(5.4, 3.0)); im = ax.imshow(Tr.values, cmap='Blues', vmin=0, vmax=0.7)
for i in range(Tr.shape[0]):
    for j in range(Tr.shape[1]): ax.text(j, i, f'{Tr.values[i, j]:.0%}\n({int(T.values[i, j])})', ha='center', va='center', fontsize=7, color='white' if Tr.values[i, j] > 0.4 else 'black')
ax.set_xticks(range(5)); ax.set_xticklabels([lab[c] for c in Tr.columns], fontsize=7, rotation=20); ax.set_yticks(range(4)); ax.set_yticklabels([lab[c] for c in Tr.index], fontsize=7.5)
ax.set_xlabel('Primary issue in next active period'); ax.set_ylabel('Primary issue'); ax.spines[:].set_visible(False)
fig.tight_layout(); fig.savefig(FIG + 'c_fig4_issue_transitions.png', dpi=300); plt.close()
print('ok', len(uniq))
