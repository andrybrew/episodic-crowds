# Re-anchoring the Cycle: replication materials

Replication materials for:

> Alamsyah, A. (2026). *Re-anchoring the cycle: Rotating conversational centers in Indonesia's 2026 multi-crisis protest cycle on X* [Manuscript submitted for publication]. *Social Movement Studies*.

The study traces 24,187 posts on X (20 October to 19 November 2026) across three protest waves and an interlude, and asks whether posting accounts, conversational anchors and issue commitments carry over between waves, each tested against null models (activity-rhythm, stable-audience and issue-propensity nulls).

## What is in this repository

| Path | Contents |
|---|---|
| `data/post_ids.csv` | One row per post in the analytical corpus: post ID, timestamp, period, pseudonymised account, conversation structure and issue flags. No post text and no handles. |
| `data/validation_300.csv` | The 300-post validation sample: the two coders' independent (blind) issue labels and the adjudicated gold label. |
| `code/` | The full analysis pipeline (Python). |
| `outputs/` | Summary statistics, tables and figures as reported in the article. Key accounts appear only as codes (C1 to C10 for curator accounts, M1 to M45 for media accounts). |
| `docs/lexicons.md` | The issue lexicons (regular expressions) and the platform-related lexicons. |

### What is not in this repository, and why

Post text, user handles, user IDs and profile data are not shared here. This follows X's developer terms, which allow redistribution of post IDs but not of full post content, and the ethical commitments of the study (exempt review by the Research Ethics Committee of Telkom University; no handles or verbatim posts are published). The raw collection is available from the author on reasonable request for non-commercial research, subject to those terms.

Accounts are pseudonymised with a salted SHA-256 hash (first 16 hex characters). The salt is not published, so hashes cannot be linked back to handles, but they are consistent within the dataset, so every account-level analysis can be reproduced.

## Data dictionary: `data/post_ids.csv`

| Column | Description |
|---|---|
| `post_id` | X post ID (use it to rehydrate posts through the X API) |
| `created_at_utc` | Post timestamp, UTC |
| `period` | `W1` = 20 Oct to 2 Nov (Wave 1, including the pre-wave week), `Int` = 3 to 9 Nov (Interlude), `W2` = 10 to 14 Nov, `W3` = 15 to 19 Nov |
| `account_hash` | Pseudonymised author |
| `conversation_root_id` | Post ID of the root of the reply tree the post belongs to (within the corpus) |
| `is_original_post` | 1 = original post, 0 = reply |
| `reply_to_account_hash` | Pseudonymised author of the post replied to (empty for original posts or parents outside the corpus) |
| `issue_protest`, `issue_fires`, `issue_credential`, `issue_economy`, `issue_mbg` | Lexicon flags (1/0) for the five issues; see `docs/lexicons.md` |

## Data dictionary: `data/validation_300.csv`

| Column | Description |
|---|---|
| `post_id` | X post ID (285 of the 300 are in the analytical corpus) |
| `coder_a_issue`, `coder_b_issue` | Labels assigned independently by coder A and coder B. Multiple issues are joined with `|`. Codes: `Demo` (protest), `Karhutla` (forest fires), `Ijazah_Gibran` (credential dispute), `Ekonomi_Danantara` (economy), `MBG` (free meals programme), `General` (none) |
| `gold_issue` | Adjudicated gold label |

## Reproducing the results

Requires Python 3.11 or later.

```bash
pip install -r requirements.txt
```

**Without the raw data**, you can reproduce the human validation (Cohen's kappa and lexicon precision, recall and F1):

```bash
cd code && python c3_validation.py
```

**With the raw data** (on request, or rehydrated from `post_ids.csv`), place a CSV at `data/raw/posts_raw.csv` with these columns: `tweet_id, date, username, display_name, user_description, user_followers_count, verified, full_text, quoted_text, lang, is_reply, in_reply_to_status_id, in_reply_to_screen_name, is_quote, media, urls` (the column names used by SocialX exports). Then run:

```bash
bash run_all.sh
```

| Step | Script | Output |
|---|---|---|
| 0 | `b0_prep.py` | Cleaned corpus: drops promoted posts and non-target languages, builds reply trees, applies the lexicons |
| 1 | `b1_actors.py` | Curator accounts (top ten non-institutional accounts by distinct repliers) and the list of media organisations |
| 2 | `b2_rq1.py` | Table 1 (waves) and issue co-occurrence null models |
| 3 | `b3_rq2.py` | Reply-network communities and assortativity |
| 4 | `c1_episodic.py` | Continuity of participation, anchor turnover, issue switching (with permutation nulls) |
| 5 | `c2_decay_figs.py` | Figures 1, 3 and 5 |
| 6 | `c3_validation.py` | Human validation statistics |
| 7 | `c4_anchor_net.py` | Figure 4 (anchor networks by period) |
| 8 | `d1_robust.py` | Rhythm null (RQ1), stable-audience and split-half benchmarks with top-k sensitivity (RQ2), propensity null and agenda-following test (RQ3), exclusions, out-of-sample curators |
| 9 | `d2_fig2.py` | Figure 2 (observed continuity against null models) |

Intermediate files (`work/`) contain handles and are excluded by `.gitignore`. Outputs regenerated from the raw data also contain handles; the files in `outputs/` here have been replaced with codes. Do not commit regenerated outputs without pseudonymising them first.

Random seeds are fixed in the scripts (`numpy` seed 7 for the null models, layout seed 3 for Figure 4). Results were produced with the package versions pinned in `requirements.txt`.

## Second article: "Broadcast from the Silos" (Social Movement Studies submission)

The same corpus is analysed in a second article on coalition framing and conversational leadership:

> Alamsyah, A. (2026). *Broadcast from the silos: Persistent strata, rotating centers and the appearance of unity in Indonesia's 2026 multi-issue protest cycle on X* [Manuscript submitted for publication]. *Social Movement Studies*.

Its analyses use only `data/post_ids.csv` (no raw data needed) and are reproduced with:

```bash
bash run_silos.sh
```

| Script (`code/silos/`) | What it computes | Output (`outputs/silos/`) |
|---|---|---|
| `f0_load.py` | Loads the corpus, ranks accounts by distinct repliers per period, defines the stratum (top 100 of a period) | intermediate files in `work/` |
| `f1_segregation.py` | Multi-issue trees and issue pairs against the post-preserving same-day null | `seg.json` |
| `f1b_null_comparison.py` | The same counts under a label-independent null (Supplementary Table S2) | printed |
| `f1c_replies_add.py` | Replies adding an issue to single-issue conversational trees | `add.json` |
| `f2_stratum_authorship.py`, `f2b_stratum_attention.py` | Out-of-sample stratum: share of bundles, share of replies to bundles and single-issue posts, bootstrap intervals | printed (`run_log.txt`) |
| `f3_stratum_nulls.py`, `f3b_stratum_pools.py` | Top ten drawn from the earlier top 100 (50, 200) against activity, no-memory and stable-audience nulls | `strat.json` |
| `f4_network_position.py`, `f4b_network_figure.py` | Louvain communities, issue assortativity, stratum position and cross-community ties; Figure 4 | `G_network_stratum.json`, `figures/Figure4_network_stratum.png` |
| `f5_uptake.py`, `f5b_audience_lockin.py` | Uptake of bundle issues; within-author audience test; agenda-driven uptake | `mech.json`, `mech2.json` |
| `f6_figures.py` | Figures 1 to 3 | `figures/` |

Seeds are fixed in each script. `run_log.txt` holds the printed results of the last run.

## Data source

Posts were collected with SocialX (socialx.id) through the official X API:

> Saputra, M. A. A., Alamsyah, A., Ramadhani, D. P., Siadari, T. S., & Fakhrurroja, H. (2026). *SocialX* (arXiv:2603.26253). https://doi.org/10.48550/arXiv.2603.26253

## Citation

If you use these materials, please cite the article and this archive (see `CITATION.cff`). Archive DOI: [10.5281/zenodo.24742523](https://doi.org/10.5281/zenodo.24742523).

## Licence

Code: MIT (see `LICENSE`). Data and outputs in `data/` and `outputs/`: CC BY 4.0.
