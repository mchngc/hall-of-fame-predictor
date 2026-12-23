# Predicting Baseball Hall of Fame Induction from Career Batting Stats

Can career batting statistics predict whether a player gets into the Hall of Fame, and which stat matters most?

This started as a five-person team project for STAT 451 (Machine Learning) at UW–Madison with Rohan Chakravarthi, Ethan Wesley Foster, Ish Patel, and Giulia Popp. After the course, I reviewed our code, found a data-filtering bug, and rebuilt the pipeline. This repo is my rebuild. I used AI coding tools (Claude) to help write and debug the rebuild script.

## What I found

Our report said we kept only position players with at least 1,000 career at-bats who had already gone through the ballot. The code never applied those filters. It summed every player in the Batting table and labeled anyone ever inducted, including managers and executives, as a Hall of Famer.

That meant the model was mostly separating career players from brief call-ups. At-bats alone scored 0.912 ROC-AUC.

## The fix

| Filter | Players | Hall of Famers |
|---|---|---|
| Appeared on a Player ballot | 1,410 | 281 |
| Excluding Negro Leagues selections (little Lahman batting data) | 1,369 | 259 |
| At least 1,000 career at-bats | 991 | 227 |
| Excluding pitchers (proxy: fewer than 2.5 AB per game) | 908 | 194 |

## Results

| | Original (buggy) | Fixed |
|---|---|---|
| Players | 24,011 | 908 |
| Hall of Famers | 1.3% | 21.4% |
| "Always no" baseline accuracy | 98.7% | 78.6% |
| Random forest test ROC-AUC | 0.964 | 0.904 |
| At-bats alone (CV ROC-AUC) | 0.912 | 0.768 |
| Hits alone (CV ROC-AUC) | 0.907 | 0.805 |

The overall score held up, but much less of it now comes from playing time. Hits remain the strongest single stat, and strikeouts are close to a coin flip.

The biggest misses show the model predicts voters, not merit: Rafael Palmeiro, Manny Ramirez, Alex Rodriguez, and Pete Rose all score as likely Hall of Famers but were never inducted.

## Limitations

- The pitcher filter is a proxy; a few 1880s pitchers slip through. The Lahman Appearances table would fix this.
- The test set has 39 Hall of Famers, so scores shift a few points with different splits.
- No era adjustment yet.

## Next steps

- Era-adjust each stat against league averages (Lahman Teams table).
- Predict vote share instead of yes/no.

## Run it

1. Download `Batting.csv` and `HallOfFame.csv` from the [Lahman Baseball Database](https://sabr.org/lahman-database/) and put them in `data/`.
2. Install and run:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/rebuild.py data
```

Data: Lahman Baseball Database by Sean Lahman, licensed under CC BY-SA 3.0.
