import pandas as pd, numpy as np, networkx as nx, pickle, json, matplotlib, os
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from matplotlib.patches import Polygon
from matplotlib.colors import to_rgba
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
d=pd.read_pickle('../../work/d.pkl'); o=pd.read_pickle('../../work/o.pkl'); top,s100,s10=pickle.load(open('../../work/top.pkl','rb'))
I=['issue_protest','issue_fires','issue_credential','issue_economy','issue_mbg']
lab=dict(zip(I,['Street protest','Forest fires','Credential dispute','Economy/Danantara','MBG']))
r=d[d.reply_to_account_hash.notna()&(d.account_hash!=d.reply_to_account_hash)]
G=nx.Graph()
for (a,b),w in r.groupby(['account_hash','reply_to_account_hash']).size().items():
    G.add_edge(a,b,weight=G[a][b]['weight']+w if G.has_edge(a,b) else w)
H=G.subgraph(max(nx.connected_components(G),key=len)).copy()
allc=sorted(nx.community.louvain_communities(H,weight='weight',seed=1),key=len,reverse=True)
Q=nx.community.modularity(H,allc,weight='weight')
TOP=8; com=allc[:TOP]; cid={n:i for i,s in enumerate(com) for n in s}
u=d.groupby('account_hash')[I].sum()
bund=set(o[o.multi].account_hash)
stats={'lcc':H.number_of_nodes(),'ncom':len(allc),'Q':Q,'stratum_in_lcc':len(s100&set(H)),'stratum_in_top8':len(s100&set(cid))}
stats['stratum_by_com']=[len(s100&s) for s in com]
stats['stratum_bundlers']=len(s100&bund)
def cross(nodes):
    c=t=0
    for n in nodes:
        if n not in cid: continue
        for m in H[n]:
            if m in cid: t+=1; c+= cid[m]!=cid[n]
    return c/t if t else None
stats['cross_all']=cross(list(cid)); stats['cross_stratum']=cross(list(s100&set(cid)))
M=nx.Graph(); M.add_nodes_from(range(TOP))
for a,b,dd in H.edges(data=True):
    if a in cid and b in cid and cid[a]!=cid[b]:
        i,j=cid[a],cid[b]; M.add_edge(i,j,weight=M[i][j]['weight']+dd['weight'] if M.has_edge(i,j) else dd['weight'])
cpos=nx.spring_layout(M,weight='weight',seed=3,k=1.6,iterations=200)
cpos={i:np.array(p)*14.5 for i,p in cpos.items()}
pos={}
for i,s in enumerate(com):
    S=H.subgraph(s); p=nx.spring_layout(S,seed=i,iterations=80,k=0.25/np.sqrt(len(s))*3)
    arr=np.array(list(p.values())); arr=arr-arr.mean(0); arr=arr/np.abs(arr).max()
    rad=1.1*np.sqrt(len(s)/800)*2.2
    for n,xy in zip(p.keys(),arr): pos[n]=cpos[i]+xy*rad
pal=['#3b5b92','#c8553d','#6a994e','#8d6a9f','#e0a030','#2a9d8f','#b56576','#5c6b73']
fig,ax=plt.subplots(figsize=(6.1,6.1))
for a,b in H.edges():
    if a in cid and b in cid and cid[a]!=cid[b]: ax.plot(*zip(pos[a],pos[b]),color='0.6',lw=0.12,alpha=0.2,zorder=1)
comlab=[]
for i,s in enumerate(com):
    S=H.subgraph(s)
    for a,b in S.edges(): ax.plot(*zip(pos[a],pos[b]),color=pal[i],lw=0.2,alpha=0.3,zorder=2)
    pts=np.array([pos[n] for n in s]); hp=pts[ConvexHull(pts).vertices]; ctr=hp.mean(0); hp=ctr+(hp-ctr)*1.12
    ax.add_patch(Polygon(hp,closed=True,facecolor=to_rgba(pal[i],0.08),edgecolor=to_rgba(pal[i],0.8),ls=(0,(4,3)),lw=1.0,zorder=0))
    deg=dict(S.degree()); nodes=list(s)
    ax.scatter(pts[:,0],pts[:,1],s=[1.5+min(deg[n],200)*0.25 for n in nodes],color=pal[i],alpha=0.8,linewidths=0,zorder=3)
    comp=u.reindex(nodes).fillna(0).sum(); k=comp.idxmax(); pur=comp.max()/max(comp.sum(),1)
    comlab.append((lab[k],round(float(pur),3),len(s)))
    ax.text(ctr[0],hp[:,1].max()+0.4,f'{lab[k]} {pur:.0%}',ha='center',va='bottom',fontsize=11,color=pal[i],zorder=5)
for n in s100:
    if n in pos:
        ax.scatter(*pos[n],s=34,facecolors='black' if n in bund else 'white',edgecolors='black',linewidths=0.8,zorder=6)
ax.scatter([],[],s=34,facecolors='black',edgecolors='black',label='Stratum account, wrote a bundle')
ax.scatter([],[],s=34,facecolors='white',edgecolors='black',label='Stratum account, no bundle')
ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(0.5,0.0),ncol=1,fontsize=11)
ax.set_aspect('equal'); ax.axis('off'); ax.margins(0.04); fig.tight_layout()
os.makedirs('../../outputs/silos/figures',exist_ok=True)
fig.savefig('../../outputs/silos/figures/Figure4_network_stratum.png',dpi=300)
stats['communities']=comlab
print(json.dumps(stats,indent=1,default=float))
json.dump(stats,open('../../outputs/silos/G_network_stratum.json','w'),indent=1,default=float)
