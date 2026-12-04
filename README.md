# Undervisited Radar

Ranks the eligible Roblox games in one snapshot most likely to pass 100,000
visits within the next 30 days. It ensembles a logistic breakout model, a
ridge model of 30-day future visits, and a decayed geometric extrapolation,
detects the week's platform drift from established games to size the shortlist
(and to output an empty list on a nothing-broke-out week), and excludes
one-day-spike games.

Run: `python3 main.py` — reads `/input/<id>.in`, writes `/output/<id>.out`.
