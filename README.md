# Undervisited Radar

Predicts which Roblox games under 25,000 total visits will pass 100,000
visits within the 30 days after a snapshot, and ranks the likeliest first.

## How it works

`main.py` (Python 3.13, standard library only) reads one snapshot and
writes a ranked list of at most 10 eligible game ids. Each eligible game
gets a breakout probability from a small logistic model fitted on the 12
public practice snapshots. The model keys on a band of steady log growth
in daily visits, the recent daily level against the visits still needed
to reach 100k, staying power (favorites/visits and session length), and
age. A week-level signal — the median last-week / first-week visits
ratio of games 90+ days old — detects weeks where nothing breaks out,
in which case the answer is the empty list.

## Run

```sh
python3 main.py                 # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json   # explicit paths (also accepted)
```

Deterministic: the same input always produces the same output bytes.
Runtime is ~40 ms per snapshot, far inside the 2-second cap.
