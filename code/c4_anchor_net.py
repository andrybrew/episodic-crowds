# Figure: per-period anchor networks (top-10 anchors and their repliers), persistent repliers highlighted.
import pandas as pd, numpy as np, json, networkx as nx, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
OUT = '../outputs/'; FIG = OUT + 'figures/'
r = pd.read_pickle('cl_ep.pkl'); P = ['W1', 'Int', 'W2', 'W3']; NAMES = {'W1': 'Wave 1', 'Int': 'Interlude', 'W2': 'Wave 2', 'W3': 'Wave 3'}
A = json.load(open('actors.json')); CUR = set(A['curators']); MED = set(A['media'])
rep = r[r.in_reply_to_screen_name.notna() & (r.username != r.in_reply_to_screen_name)]
ind = rep.groupby(['wave', 'in_reply_to_screen_name']).username.nunique()
top = {w: list(ind[w].sort_values(ascending=False).head(10).index) for w in P}
multi_anchor = {h for h in set().union(*top.values()) if sum(h in top[w] for w in P) > 1}
persist = set(r[r.persist].username)
fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.4)); axes = axes.ravel()
S = {}
for ax, w in zip(axes, P):
    e = rep[(rep.wave == w) & rep.in_reply_to_screen_name.isin(top[w])][['username', 'in_reply_to_screen_name']].drop_duplicates()
    G = nx.Graph(); G.add_edges_from(e.values)
    H = G.copy(); H.add_edges_from(('__hub__', h) for h in top[w] if h in H)
    pos = nx.spring_layout(H, k=1.6 / np.sqrt(H.number_of_nodes()), iterations=200, seed=3); pos.pop('__hub__')
    rp = [n for n in G if n not in top[w]]
    pers = [n for n in rp if n in persist]; epi = [n for n in rp if n not in persist]
    S[w] = dict(repliers=len(rp), persistent_share=len(pers) / len(rp), bridging=int(sum(1 for n in rp if G.degree(n) > 1)))
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.15, edge_color='0.8', alpha=0.6)
    nx.draw_networkx_nodes(G, pos, nodelist=epi, node_size=3, node_color='0.72', ax=ax, linewidths=0)
    nx.draw_networkx_nodes(G, pos, nodelist=pers, node_size=3, node_color='#3b5b92', ax=ax, linewidths=0)
    for h in top[w]:
        c = '#c8553d' if h in CUR else ('#e0a030' if h in MED else '#6a994e')
        ax.scatter(*pos[h], s=40 + 12 * np.sqrt(G.degree(h)), color=c, edgecolor='black' if h in multi_anchor else 'white', linewidth=1.3 if h in multi_anchor else 0.5, zorder=5)
    ax.set_title(f"{NAMES[w]}\n{len(rp):,} repliers, {S[w]['persistent_share']:.0%} persistent", fontsize=9)
    ax.axis('off')
from matplotlib.lines import Line2D
leg = [Line2D([], [], marker='o', ls='', color='#c8553d', ms=6, label='Anchor: curator'), Line2D([], [], marker='o', ls='', color='#e0a030', ms=6, label='Anchor: news medium'),
       Line2D([], [], marker='o', ls='', color='#6a994e', ms=6, label='Anchor: other'), Line2D([], [], marker='o', ls='', mfc='white', mec='black', mew=1.3, ms=6, label='Anchor in 2+ periods'),
       Line2D([], [], marker='o', ls='', color='#3b5b92', ms=3, label='Replier active in 2+ periods'), Line2D([], [], marker='o', ls='', color='0.72', ms=3, label='Replier active in one period')]
fig.legend(handles=leg, loc='lower center', ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FIG + 'c_fig_anchor_networks.png', dpi=300); plt.close()
Sm = json.load(open(OUT + 'C_episodic_summary.json')); Sm['anchor_networks'] = S; json.dump(Sm, open(OUT + 'C_episodic_summary.json', 'w'), indent=1, default=float)
print(json.dumps(S, indent=1), len(multi_anchor))
