# Data pack (not included)

The data pack belongs to the competition organisers, so it is not published here. The ball-by-ball file is also larger than GitHub's 100 MB limit for a single file.

Copy these seven files into this folder with their original names:

| File | Lines |
|---|---|
| `ball_by_ball (1).csv` | 462,044 |
| `comps.csv` | 174 |
| `matches.csv` | 2,053 |
| `player_team_competition_mapping.csv` | 15,688 |
| `players.csv` | 4,261 |
| `playing_eleven.csv` | 70,497 |
| `teams.csv` | 815 |

Then run `python3 check_data_pack.py` from the repository root. It confirms each file against `inputs/data_pack_manifest.json` (size, line count and SHA-256 hash).
