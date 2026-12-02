# Step 1: classify key actor types (curator and media accounts) from account activity.
import pandas as pd, numpy as np, json
r = pd.read_pickle('cl.pkl')
# Legacy/professional news organisations with >=100k followers, identified manually from account name and bio
MEDIA = ['business','Metro_TV','tvOneNews','kompascom','KompasTV','CNNIndonesia','VIVAcoid','liputan6dotcom','501Awani','RadioElshinta',
 'tempodotco','BBCIndonesia','bharianmy','hmetromy','mediaindonesia','tribunnews','antaranews','kumparan','straits_times','bernamadotcom',
 'Beritasatu','e100ss','Bisniscom','hariankompas','TirtoID','NST_Online','jawapos','merdekadotcom','SINDOnews','officialinews_','KontanNews',
 'IDNTimes','NarasiNewsroom','SonoraFM92','mojokdotco','kosmo_online','cnbcindonesia','MongabayID','Harian_Jogja','projectm_org',
 'KompasTekno','haluanharian','suaramerdeka','tribunpontianak','tribunmedan']
u = r.groupby('username').agg(dn=('display_name','first'), desc=('user_description','first'), fol=('user_followers_count','max')).reset_index()
s = (u.username + ' ' + u.dn.fillna('') + ' ' + u.desc.fillna('')).str.lower()
inst_pat = (r'humas|\bpolri|\bpolda|\bpolres|\bpolsek|polresta|kemen|kementerian|pemprov|pemkab|pemkot|\bbnpb|\bbpbd|setneg|setkab|sekretariat|'
            r'\btni\b|kodam|korem|kodim|\bdpr\b|\bdprd|\bmpr\b|bupati|gubernur|akun resmi|official account|brimob|manggala agni|\bklhk|universitas|'
            r'\bpartai|\bdpp\b|\bberita|\bnews\b|\bmedia\b|portal|redaksi|\btv\b|radio|kantor berita')
INST = set(u[s.str.contains(inst_pat)].username) | set(MEDIA)
rep = r[r.in_reply_to_screen_name.notna() & (r.username != r.in_reply_to_screen_name)]
uniq = rep.groupby('in_reply_to_screen_name').username.nunique().sort_values(ascending=False)
fol = u.set_index('username').fol; desc = u.set_index('username').desc
print('Top 25 by distinct repliers (I = institutional/media, excluded):')
for h, v in uniq.head(25).items():
    print(f"{'I' if h in INST else ' '} {h:20s} {v:5d} fol={fol.get(h)} | {str(desc.get(h))[:80]!r}")
CUR = [h for h in uniq.index if h not in INST][:10]
print('CURATORS', CUR)
r['actor'] = np.where(r.username.isin(CUR), 'curator', np.where(r.username.isin(MEDIA), 'media', 'other'))
m = r[r.main]
print('media accounts in corpus', len(set(MEDIA) & set(r.username)), 'posting original posts', m[m.actor == 'media'].username.nunique())
print('curators posting original posts', m[m.actor == 'curator'].username.nunique(), m[m.actor == 'curator'].username.value_counts().to_dict())
print('curator followers', {h: int(fol.get(h)) for h in CUR})
json.dump({'curators': CUR, 'media': MEDIA}, open('actors.json', 'w'), indent=1)
r.to_pickle('cl.pkl')
