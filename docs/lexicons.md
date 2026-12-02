# Lexicons

Applied case-insensitively to the post's own text (leading @-mentions removed) plus any quoted text. A post can match several issues. Patterns are Python regular expressions; `\b` marks a word boundary.

## Issue lexicons

| Issue | Pattern |
|---|---|
| Protest | `\bdemo\b\|\bdemonstra\|unjuk rasa\|\btrisakti\|\bmahasiswa\|\baksi\b\|\bbem\b\|\bugm\b\|\bjogja\|\byogya\|\bistana\b\|indonesiasadar\|\bpolisi\|\baparat\|\bparcok\|\brepresi\|ditangkap\|penangkapan\|ditahan\|gas air mata\|\bricuh\|kericuhan` |
| Fires | `karhutla\|kabut asap\|\basap\b\|kebakaran hutan\|kebakaran lahan\|\bgambut\|\bkalimantan\|\bkalbar\b\|\bkalteng\b\|\bsumatera\|\briau\b\|\bjambi\b\|bencana nasional\|\bhaze\b` |
| Credential | `\bijazah\|\bgibran\|\bfufufafa\|\bsuket\b\|\bwapres\b\|wakil presiden` |
| Economy | `\bdanantara\|\brupiah\|\bpajak\|\bapbn\b\|\bkopdes\|koperasi desa\|koperasi merah putih\|\bekonomi\|\bphk\b\|\butang\b\|\bkorupsi\|\bkoruptor` |
| MBG | `\bmbg\b\|makan bergizi\|bergizi gratis\|badan gizi\|\bsppg\b\|\bompreng` |

The credential lexicon is version 2: the names of the former president were removed after human validation because they lowered precision (0.56 to 0.61). Recall stayed at 1.00.

## Platform-related lexicons (descriptive only)

| Sub-frame | Pattern |
|---|---|
| f_buzzer | `\bbuzzer\|\bbuzer\|\bpendengung\|\bbzr\b` |
| f_censor | `takedown\|take down\|shadowban\|shadow ban\|diblokir\|\bblokir\|\bsuspend\|\bkomdigi\|\bkomdege\|dibungkam\|\bsensor\|diturunkan` |
| f_mobil | `algoritm\|naikkan\|naikin\|up terus\|jangan stop\|bantu (rt\|repost\|retweet\|up\|sebar)\|ramaikan\|trending\|terus suarakan\|tetap suarakan\|tenggelam` |
