# Human validation: inter-coder agreement (coder A vs coder B, blind) and lexicon validity
# against adjudicated gold labels. Runs from the deposited files alone (no raw data needed).
import pandas as pd, json
def kappa(a, b):
    a = pd.Series(a).astype(str).values; b = pd.Series(b).astype(str).values; c = sorted(set(a) | set(b))
    po = (a == b).mean(); pe = sum((a == x).mean() * (b == x).mean() for x in c); return (po - pe) / (1 - pe), po
OUT = '../outputs/'
V = pd.read_csv('../data/validation_300.csv', dtype={'post_id': str})
P = pd.read_csv('../data/post_ids.csv', dtype={'post_id': str})
gm = {'Demo': 'Protest', 'Karhutla': 'Fires', 'Ijazah_Gibran': 'Credential', 'Ekonomi_Danantara': 'Economy', 'MBG': 'MBG'}
S = dict(n=len(V), full_label_kappa=kappa(V.coder_a_issue, V.coder_b_issue),
         issue_label_disagreements=int((V.coder_a_issue != V.coder_b_issue).sum()))
m = V.merge(P[['post_id'] + ['issue_' + c.lower() for c in gm.values()]], on='post_id'); S['in_corpus'] = len(m)
rows = []
for g, c in gm.items():
    a = V.coder_a_issue.str.contains(g); b = V.coder_b_issue.str.contains(g); kc, po = kappa(a, b)
    h = m.gold_issue.str.contains(g); l = m['issue_' + c.lower()].astype(bool)
    tp = (h & l).sum(); Pr = tp / l.sum(); Rc = tp / h.sum(); kl, _ = kappa(h, l)
    rows.append(dict(category=c, coder_kappa=kc, coder_agree=po, gold_pos=int(h.sum()), lex_pos=int(l.sum()),
                     precision=Pr, recall=Rc, F1=2 * Pr * Rc / (Pr + Rc), lex_gold_kappa=kl))
T = pd.DataFrame(rows); S['per_category'] = T.round(3).to_dict('records')
print(json.dumps(S, indent=1, default=float)); print(T.round(3).to_string())
T.to_csv(OUT + 'C_validation_table.csv', index=False); json.dump(S, open(OUT + 'C_validation_summary.json', 'w'), indent=1, default=float)
