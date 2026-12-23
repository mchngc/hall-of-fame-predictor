"""Reproduce the STAT 451 Group 8 Hall of Fame model, then rebuild it with the
filters the report describes. Usage: python3 -I rebuild.py <data_dir>"""
import sys
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, recall_score, accuracy_score

DATA = sys.argv[1]
SEED = 42
STATS = ["H", "HR", "RBI", "SB", "BB", "SO", "AB"]
FEATS = STATS + ["AVG"]
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

batting = pd.read_csv(f"{DATA}/Batting.csv")
hof = pd.read_csv(f"{DATA}/HallOfFame.csv")


def models():
    return {
        "Logistic regression": GridSearchCV(
            make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)),
            {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}, cv=cv, scoring="roc_auc"),
        "KNN": GridSearchCV(
            make_pipeline(StandardScaler(), KNeighborsClassifier()),
            {"kneighborsclassifier__n_neighbors": [3, 5, 9, 15, 21]}, cv=cv, scoring="roc_auc"),
        "Random forest": GridSearchCV(
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"n_estimators": [300], "max_depth": [5, 10, 15], "min_samples_leaf": [1, 3, 5]},
            cv=cv, scoring="roc_auc"),
    }


def evaluate(df, name):
    X, y = df[FEATS], df["HOF"]
    print(f"\n=== {name} ===")
    print(f"Players: {len(df)} | Hall of Famers: {y.sum()} ({y.mean():.1%})")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Test set: {len(yte)} players, {yte.sum()} Hall of Famers")
    print(f"Baseline 'always no' accuracy: {1 - yte.mean():.1%}")
    out = {}
    for mname, gs in models().items():
        gs.fit(Xtr, ytr)
        p = gs.predict_proba(Xte)[:, 1]
        out[mname] = (gs.best_score_, roc_auc_score(yte, p), recall_score(yte, p >= 0.5),
                      accuracy_score(yte, p >= 0.5), gs.best_params_)
        print(f"  {mname:20s} CV AUC {gs.best_score_:.3f} | test AUC {out[mname][1]:.3f} | "
              f"recall {out[mname][2]:.0%} | acc {out[mname][3]:.1%} | {gs.best_params_}")
    print("  Single-stat CV AUC (logistic regression):")
    single = {}
    for f in FEATS:
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
        single[f] = cross_val_score(m, Xtr[[f]], ytr, cv=cv, scoring="roc_auc").mean()
    for f, s in sorted(single.items(), key=lambda kv: -kv[1]):
        print(f"    {f:4s} {s:.3f}")
    return out, single


# ---------- A. Original pipeline, as written on the slides ----------
career = batting.groupby("playerID")[STATS].sum()
career["AVG"] = career.H / career.AB
inducted = hof[hof["inducted"] == "Y"]["playerID"].unique()
career["HOF"] = career.index.isin(inducted).astype(int)
career[:] = SimpleImputer(strategy="constant", fill_value=0).fit_transform(career)
print("Original: players with 0 career AB:", int((career.AB == 0).sum()))
print("Original: mean hits, non-HOF vs HOF:", career.groupby("HOF").H.mean().round(1).to_dict())
evaluate(career, "A. ORIGINAL (no filters, any inductee)")

# ---------- B. Fixed pipeline ----------
players = hof[hof.category == "Player"]
ballot_ids = set(players.playerID)
hof_players = set(players.loc[players.inducted == "Y", "playerID"])
# Negro Leagues inductees: Lahman batting covers little or none of their careers.
negro = set(players.loc[players.votedBy.str.contains("Negro", na=False), "playerID"])
# Still pending: never inducted and on the most recent ballot year in the data.
last_year = players.groupby("playerID").yearid.max()
pending = set(last_year[last_year == players.yearid.max()].index) - hof_players

c = batting.groupby("playerID")[STATS + ["G"]].sum()
c["AVG"] = c.H / c.AB
c["AB_per_G"] = c.AB / c.G
c["HOF"] = c.index.isin(hof_players).astype(int)
steps = [("on a Player ballot", c.index.isin(ballot_ids)),
         ("not a Negro Leagues selection", ~c.index.isin(negro)),
         ("ballot outcome known", ~c.index.isin(pending)),
         (">= 1,000 career AB", c.AB >= 1000),
         ("AB per game >= 2.5 (pitcher proxy)", c.AB_per_G >= 2.5)]
keep = pd.Series(True, index=c.index)
print("\nFilter funnel:")
for label, mask in steps:
    before_hof = c.loc[keep, "HOF"].sum()
    keep &= mask
    print(f"  {label:38s} -> {keep.sum():6d} players, {c.loc[keep, 'HOF'].sum():4d} HOF "
          f"(removed {before_hof - c.loc[keep, 'HOF'].sum()} HOF)")
dropped_by_pitch = c[(c.index.isin(hof_players)) & (c.AB >= 1000) & (c.AB_per_G < 2.5)
                     & c.index.isin(ballot_ids) & ~c.index.isin(negro)]
print("  HOF removed by pitcher proxy (check these):", list(dropped_by_pitch.index))
fixed = c[keep]
print("Fixed: mean hits, non-HOF vs HOF:", fixed.groupby("HOF").H.mean().round(1).to_dict())
out, single = evaluate(fixed, "B. FIXED (filters from the report)")

# Biggest misses from the best model, refit on all fixed data via CV predictions
from sklearn.model_selection import cross_val_predict
rf = RandomForestClassifier(n_estimators=300, max_depth=out["Random forest"][4]["max_depth"],
                            min_samples_leaf=out["Random forest"][4]["min_samples_leaf"],
                            random_state=SEED, n_jobs=-1)
p = cross_val_predict(rf, fixed[FEATS], fixed.HOF, cv=cv, method="predict_proba")[:, 1]
fixed = fixed.assign(p=p)
print("\nLeast likely Hall of Famers (model says no):")
print(fixed[fixed.HOF == 1].nsmallest(6, "p")[["H", "HR", "AVG", "AB", "p"]].round(3).to_string())
print("\nMost likely non-Hall of Famers (model says yes):")
print(fixed[fixed.HOF == 0].nlargest(6, "p")[["H", "HR", "AVG", "AB", "p"]].round(3).to_string())
fixed.to_csv(f"{DATA}/../fixed_dataset_with_cv_probs.csv")
