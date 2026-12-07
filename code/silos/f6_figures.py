import pandas as pd, numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
OUT='../../outputs/silos/figures/'
d=pd.read_pickle('../../work/d.pkl'); I=['issue_protest','issue_fires','issue_credential','issue_economy','issue_mbg']
L=['Street protest','Forest fires','Credential dispute','Economy/Danantara','MBG']
C=['#3b5b92','#c8553d','#6a994e','#8d6a9f','#e0a030']
d['day']=pd.to_datetime(d.created_at_utc.str[:10])
# Fig1
g=d[d.day>='2026-10-27'].groupby('day')[I].sum()
acc=d[d.day>='2026-10-27'].groupby('day').account_hash.nunique()
fig,ax=plt.subplots(2,1,figsize=(6.1,5.6),sharex=True,gridspec_kw={'height_ratios':[2,1]})
for i,c in zip(I,C): ax[0].plot(g.index,g[i],color=c,lw=1.6,label=L[I.index(i)])
ax[0].set_ylabel('Issue-labelled posts'); ax[0].legend(frameon=False,fontsize=11,ncol=3,loc='lower center',bbox_to_anchor=(0.5,1.0),handlelength=1.2,columnspacing=0.8)
ax[1].bar(acc.index,acc.values,color='0.55'); ax[1].set_ylabel('Active accounts')
for a in ax:
    for s,e,t in [('2026-10-27','2026-11-02','Wave 1'),('2026-11-10','2026-11-14','Wave 2'),('2026-11-15','2026-11-19','Wave 3')]:
        a.axvspan(pd.Timestamp(s)-pd.Timedelta(hours=12),pd.Timestamp(e)+pd.Timedelta(hours=12),color='0.9' if t!='Wave 2' else '0.82',zorder=0)
for s,t in [('2026-10-30','Wave 1'),('2026-11-12','Wave 2'),('2026-11-17','Wave 3')]:
    ax[1].text(pd.Timestamp(s),ax[1].get_ylim()[1]*1.0,t,ha='center',va='top',fontsize=11)
import matplotlib.dates as mdates
ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b')); ax[1].xaxis.set_major_locator(mdates.DayLocator(interval=4))
fig.tight_layout(); fig.savefig(OUT+'Figure1_daily_volume.png',dpi=300); plt.close()
# Fig2
seg=json.load(open('../../outputs/silos/seg.json')); add=json.load(open('../../outputs/silos/add.json'))
fig,ax=plt.subplots(1,2,figsize=(6.1,4.0),gridspec_kw={'width_ratios':[1,1.15]})
labs=['All trees','Conversational trees','Replies add an issue']
ob=[seg['all_obs'],seg['conv_obs'],add['obs']]; nu=[seg['all_null'],seg['conv_null'],add['null']]
y=np.arange(3)[::-1]
ax[0].barh(y+0.2,ob,0.4,color='#3b5b92',label='Observed')
ax[0].barh(y-0.2,[n[0] for n in nu],0.4,color='0.7',xerr=[[n[0]-n[1] for n in nu],[n[2]-n[0] for n in nu]],capsize=3,label='Null')
ax[0].set_yticks(y); ax[0].set_yticklabels(['All\ntrees','Conver-\nsational\ntrees','Replies\nadd an\nissue'],fontsize=11); ax[0].set_xlabel('Multi-issue trees'); ax[0].set_xticks([0,500,1000]); ax[0].legend(frameon=False,fontsize=11,loc='upper center',bbox_to_anchor=(0.45,-0.2),ncol=2,handlelength=1)
ax[0].set_title('A',loc='left',fontweight='bold')
sn={'protest':'Protest','fires':'Fires','credential':'Credential','economy':'Economy','mbg':'MBG'}
pp=sorted(seg['pairs'].items(),key=lambda kv:kv[1][2])
names=[f"{sn[k.split('-')[0]]}–{sn[k.split('-')[1]]}" for k,_ in pp]; z=[v[2] for _,v in pp]
fisc=['economy' in k or 'mbg' in k for k,_ in pp]
ax[1].barh(range(len(z)),z,color=['#e0a030' if f else '#3b5b92' for f in fisc])
ax[1].set_yticks(range(len(z))); ax[1].set_yticklabels(names,fontsize=11); ax[1].axvline(0,color='k',lw=0.8)
ax[1].set_xlabel('z (observed vs null)'); ax[1].set_title('B',loc='left',fontweight='bold')
fig.tight_layout(); fig.savefig(OUT+'Figure2_segregation.png',dpi=300); plt.close()
# Fig3
fig,ax=plt.subplots(2,1,figsize=(6.1,4.4))
v=[2.0,7.7,8.5]; lo=[2.0,6.5,8.5]; hi=[2.0,8.7,8.5]
y=np.arange(3)[::-1]
ax[0].barh(y,v,color=['#3b5b92','0.7','0.85'],xerr=[[v[i]-lo[i] for i in range(3)],[hi[i]-v[i] for i in range(3)]],capsize=3)
ax[0].set_yticks(y); ax[0].set_yticklabels(['Observed','Stable-audience null','Split-half benchmark'],fontsize=11)
ax[0].set_xlim(0,10.5); ax[0].set_xlabel('Top-10 accounts shared by adjacent periods'); ax[0].set_title('A  The top rotates',loc='left',fontweight='bold',fontsize=11)
S=json.load(open('../../outputs/silos/strat.json'))
vals=[S['obs'],S['volume'][0],S['nomem'][0],S['stable'][0]]
ci=[None,S['volume'][1:],S['nomem'][1:],S['stable'][1:]]
y=np.arange(4)[::-1]
ax[1].barh(y,vals,color=['#3b5b92','0.7','0.7','0.85'],xerr=[[0 if c is None else max(0,vals[i]-c[0]) for i,c in enumerate(ci)],[0 if c is None else max(0,c[1]-vals[i]) for i,c in enumerate(ci)]],capsize=3)
ax[1].set_yticks(y); ax[1].set_yticklabels(['Observed','Activity null','No-memory null','Stable-audience null'],fontsize=11)
ax[1].set_xlim(0,10.5); ax[1].set_xlabel('Top-10 accounts drawn from the prior top-100'); ax[1].set_title('B  The stratum persists',loc='left',fontweight='bold',fontsize=11)
fig.tight_layout(); fig.savefig(OUT+'Figure3_stratum.png',dpi=300); plt.close()
print('ok')
