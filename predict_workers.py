"""
Neural network that recommends HOW MANY WORKERS to send to a site.
Usage: python predict_workers.py nurdle_patrol.csv

Idea
  1. Train a NN on real patrols:  (location, date, nearby history, strand line, VOLUNTEERS, MINUTES)
                                   -> pellets actually collected (raw 'Amount Collected').
  2. For a new site, ask the NN "what if we send 1, 2, 3 ... N people?"
  3. Recommended workers = the point where one more person adds less than a threshold
     (diminishing returns; threshold inspired by Norway's 0.5 L/person/day stop rule).
Caveat: patrols are mostly 1-5 volunteers; predictions for large crews are extrapolation.
"""
import sys, numpy as np, pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from train_nn import load, history_features

N_TRAIN = 3000
MAX_WORKERS = 40
PELLETS_PER_KG = 47000                         # KIMO / Norner figure
STOP_KG_PER_PERSON_DAY = 0.27                  # Norway 0.5 L/person/day x ~0.55 kg/L (approx.)
HOURS_PER_DAY = 6                              # ASSUMPTION: tide-limited shift
SEARCH_SHARE = 1/200                           # ASSUMPTION: a 10-min 1-person search finds ~1/200 of a site's pellets
                                               # -> sets the stock on the beach so crews can deplete it

def features(df, volunteers, minutes, hist):
    doy = df["date"].dt.dayofyear.values
    return np.c_[df["Latitude"], df["Longitude"], np.sin(2*np.pi*doy/365), np.cos(2*np.pi*doy/365),
                 df["strand"], hist, np.log1p(volunteers), np.log1p(minutes)]

def recommend(model, row_df, hist_row):
    """Sweep crew size for one site; return recommended workers and the curve."""
    minutes = HOURS_PER_DAY * 60
    ws = np.arange(1, MAX_WORKERS + 1)
    X = features(pd.concat([row_df]*len(ws)), ws, np.full(len(ws), minutes), np.repeat(hist_row[None], len(ws), 0))
    pellets = np.expm1(model.predict(X)).clip(min=0)
    pellets = np.maximum.accumulate(pellets)               # more people never collect less
    # depletion: a beach only holds so many pellets. Estimate stock from a 1-person, 10-min search.
    X1 = features(row_df, np.array([1]), np.array([10]), hist_row[None])
    stock = max(np.expm1(model.predict(X1))[0], 1) / SEARCH_SHARE
    pellets = stock * (1 - np.exp(-pellets / stock))        # can't collect more than is there
    kg = pellets / PELLETS_PER_KG
    marginal = np.diff(np.r_[0, kg])                        # kg added by each extra person per day
    ok = np.where(marginal >= STOP_KG_PER_PERSON_DAY)[0]
    return (int(ws[ok[-1]]) if len(ok) else 0), ws, kg

if __name__ == "__main__":
    df = load(sys.argv[1] if len(sys.argv) > 1 else "nurdle_patrol.csv")
    df = df[(df["Volunteers"] > 0) & (df["Collecting Time"] > 0)].reset_index(drop=True)
    hist = history_features(df)
    y = np.log1p(df["Amount Collected"].clip(lower=0).values)
    X = features(df, df["Volunteers"].values, df["Collecting Time"].values, hist)
    n = min(N_TRAIN, int(len(df)*0.8))

    model = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                                                         max_iter=500, random_state=0))
    model.fit(X[:n], y[:n])
    pred = model.predict(X[n:])
    print(f"Trained on {n} patrols, tested on {len(df)-n} later patrols")
    print(f"  Test MAE (log pellets): NN {np.mean(np.abs(pred-y[n:])):.3f} | "
          f"baseline average {np.mean(np.abs(y[:n].mean()-y[n:])):.3f}")
    print(f"  Volunteers in training data: median {int(df['Volunteers'][:n].median())}, "
          f"max {int(df['Volunteers'][:n].max())}  (crews above this are extrapolation)")

    rows = []
    for i in range(n, len(df)):
        w, _, kg = recommend(model, df.iloc[[i]], hist[i])
        rows.append(dict(location=df.loc[i, "Location"], lat=df.loc[i, "Latitude"], lon=df.loc[i, "Longitude"],
                         date=df.loc[i, "date"].date(), recommended_workers=w,
                         kg_per_day_at_recommendation=round(kg[w-1], 2) if w else 0))
    out = pd.DataFrame(rows)
    out.to_csv("worker_recommendations.csv", index=False)
    print("\nTop sites by recommended workers:")
    print(out.sort_values("recommended_workers", ascending=False).head(10).to_string(index=False))
    print("\nSaved worker_recommendations.csv")
