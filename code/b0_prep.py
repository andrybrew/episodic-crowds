# Step 0: build the analytical corpus (cl.pkl) from the hydrated raw posts in data/raw/.
import pandas as pd, numpy as np, re, json, sys
RAW = sys.argv[1] if len(sys.argv) > 1 else '../data/raw/posts_raw.csv'
r = pd.read_csv(RAW, low_memory=False, dtype={'tweet_id': str, 'in_reply_to_status_id': str, 'in_reply_to_user_id': str, 'user_id': str, 'quoted_tweet_id': str})
log = {'raw': len(r), 'raw_unique_ids': r.tweet_id.nunique()}
r = r.drop_duplicates('tweet_id')
r['d'] = pd.to_datetime(r.date)
# 1. promoted posts: flagged as reply but no parent id (ads injected into search results)
ad = (r.is_reply.astype(str).str.lower() == 'true') & r.in_reply_to_status_id.isna()
log['ads_removed'] = int(ad.sum()); r = r[~ad]
# 2. language
keep_lang = ['in', 'en', 'qme', 'und', 'zxx', 'tl']
log['pt_es_removed'] = int(r.lang.isin(['pt', 'es']).sum())
log['other_lang_removed'] = int((~r.lang.isin(keep_lang + ['pt', 'es'])).sum())
r = r[r.lang.isin(keep_lang)]
# 3. date window
log['pre_window_removed'] = int((r.d < '2026-10-20').sum()); r = r[r.d >= '2026-10-20'].copy()
# text
r['own'] = r.full_text.fillna('').str.lower().str.replace(r"^'?(@\w+\s*)+", "", regex=True)
r['txt'] = (r['own'] + ' ' + r.quoted_text.fillna('').str.lower())
r['main'] = r.in_reply_to_status_id.isna()          # original post (not a reply)
# 4. reply trees: follow parent links that stay inside the corpus
par = dict(zip(r.tweet_id, r.in_reply_to_status_id))
ids = set(r.tweet_id); root = {}
def find(t):
    path = []
    while True:
        if t in root: rt = root[t]; break
        p = par.get(t)
        if p is None or (isinstance(p, float)) or p not in ids: rt = t; break
        path.append(t); t = p
    for x in path: root[x] = rt
    root[t] = rt
    return rt
r['root'] = [find(t) for t in r.tweet_id]
r['root_is_main'] = r.root.map(dict(zip(r.tweet_id, r.main)))
# 5. issue lexicons (Appendix B)
LEX = {
 'Protest':    r'\bdemo\b|\bdemonstra|unjuk rasa|\btrisakti|\bmahasiswa|\baksi\b|\bbem\b|\bugm\b|\bjogja|\byogya|\bistana\b|indonesiasadar|\bpolisi|\baparat|\bparcok|\brepresi|ditangkap|penangkapan|ditahan|gas air mata|\bricuh|kericuhan',
 'Fires':      r'karhutla|kabut asap|\basap\b|kebakaran hutan|kebakaran lahan|\bgambut|\bkalimantan|\bkalbar\b|\bkalteng\b|\bsumatera|\briau\b|\bjambi\b|bencana nasional|\bhaze\b',
 'Credential': r'\bijazah|\bgibran|\bfufufafa|\bsuket\b|\bwapres\b|wakil presiden',  # v2: former-president names removed after human validation (precision)
 'Economy':    r'\bdanantara|\brupiah|\bpajak|\bapbn\b|\bkopdes|koperasi desa|koperasi merah putih|\bekonomi|\bphk\b|\butang\b|\bkorupsi|\bkoruptor',
 'MBG':        r'\bmbg\b|makan bergizi|bergizi gratis|badan gizi|\bsppg\b|\bompreng',
}
ISS = list(LEX)
for k, p in LEX.items(): r[k] = r.txt.str.contains(p, regex=True)
r['n_iss'] = r[ISS].sum(1)
# 6. platform meta-discourse (three sub-frames; meta = any)
SUB = {
 'f_buzzer': r'\bbuzzer|\bbuzer|\bpendengung|\bbzr\b',
 'f_censor': r'takedown|take down|shadowban|shadow ban|diblokir|\bblokir|\bsuspend|\bkomdigi|\bkomdege|dibungkam|\bsensor|diturunkan',
 'f_mobil':  r'algoritm|naikkan|naikin|up terus|jangan stop|bantu (rt|repost|retweet|up|sebar)|ramaikan|trending|terus suarakan|tetap suarakan|tenggelam',
}
for k, p in SUB.items(): r[k] = r.txt.str.contains(p, regex=True)
r['meta'] = r[list(SUB)].any(axis=1)
# controls
r['logfol'] = np.log1p(r.user_followers_count.fillna(0))
r['verified_b'] = r.verified.astype(str).str.lower() == 'true'
r['has_media'] = r.media.fillna('[]') != '[]'
r['has_url'] = r.urls.fillna('[]') != '[]'
r['quote_b'] = r.is_quote.astype(str).str.lower() == 'true'
r['len'] = np.log1p(r.own.str.len())
r['day'] = r.d.dt.strftime('%m%d')
r['multi'] = r.n_iss >= 2
sz = r.root.value_counts(); r['tree_size'] = r.root.map(sz)
log.update(n=len(r), accounts=int(r.username.nunique()), main=int(r.main.sum()), replies=int((~r.main).sum()),
           trees=int(r.root.nunique()), singleton_trees=int((sz == 1).sum()),
           trees_rooted_in_main=int(r[r.tweet_id == r.root].main.sum()),
           replies_parent_missing=int(((~r.main) & (r.tweet_id == r.root)).sum()),
           untagged_share=float((r.n_iss == 0).mean()), issue_counts={k: int(r[k].sum()) for k in ISS},
           meta_main=int(r[r.main].meta.sum()), meta_all=int(r.meta.sum()))
print(json.dumps(log, indent=1))
r.to_pickle('cl.pkl'); json.dump(log, open('b0_log.json', 'w'), indent=1)
