"""
Neural network: predict nurdle density at a location + date from past surveys (Nurdle Patrol CSV).
Usage:  python train_nn.py nurdle_patrol.csv
Outputs: printed test metrics vs baselines, nn_test_predictions.csv, density_model.pkl

Task  : given (where, when, what nearby patrols found BEFORE this date) -> predict how many nurdles
        a standard search will find (log scale). This is the planner's missing input: density at
        sites nobody has surveyed yet.
Split : rows sorted by date; first 3000 = train (past), rest = test (future). No peeking at the future.
"""
import sys, pickle, numpy as np, pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

N_TRAIN = 3000
RADIUS_KM = 10.0

def load(path):
    df = pd.read_csv(path, sep=None, engine="python")          # handles tab or comma
    df.columns = [c.strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["Patrol Date"], errors="coerce")
    df = df.dropna(subset=["date", "Latitude", "Longitude", "Standardized Amount Collected"])
    df = df.sort_values("date").reset_index(drop=True)
    df["y"] = np.log1p(df["Standardized Amount Collected"].clip(lower=0))
    df["strand"] = df["New Strand Line"].astype(str).str.upper().eq("TRUE").astype(float)
    return df

def hav(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371*2*np.arcsin(np.sqrt(a))

def history_features(df):
    """For each patrol, summarise ONLY earlier patrols within RADIUS_KM (no future leakage)."""
    lat, lon, y, t = df["Latitude"].values, df["Longitude"].values, df["y"].values, df["date"].values
    feats = np.zeros((len(df), 4))
    for i in range(len(df)):
        past = t < t[i]
        if not past.any():
            feats[i] = [0, 0, RADIUS_KM, 0]; continue
        d = hav(lat[i], lon[i], lat[past], lon[past])
        near = d < RADIUS_KM
        if near.any():
            w = 1 / (d[near] + 0.5)
            feats[i] = [np.average(y[past][near], weights=w), y[past][near].max(), d[near].min(), np.log1p(near.sum())]
        else:
            feats[i] = [0, 0, RADIUS_KM, 0]
    return feats

def build_X(df):
    doy = df["date"].dt.dayofyear.values
    base = np.c_[df["Latitude"], df["Longitude"], np.sin(2*np.pi*doy/365), np.cos(2*np.pi*doy/365), df["strand"]]
    return np.c_[base, history_features(df)]

BANDS = [0, 1, 31, 101, 1001]   # Fidra map bands: 0 | 1-30 | 31-100 | 101-1000 | >1000
def band(counts): return np.digitize(counts, BANDS[1:])

if __name__ == "__main__":
    df = load(sys.argv[1] if len(sys.argv) > 1 else "nurdle_patrol.csv")
    print(f"{len(df)} usable patrols, {df['date'].min().date()} to {df['date'].max().date()}")
    X, y = build_X(df), df["y"].values
    n = min(N_TRAIN, int(len(df)*0.8))
    Xtr, Xte, ytr, yte = X[:n], X[n:], y[:n], y[n:]

    model = make_pipeline(StandardScaler(),
                          MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                                       max_iter=500, random_state=0))
    model.fit(Xtr, ytr)
    pred = model.predict(Xte).clip(min=0)

    mae = lambda a, b: np.mean(np.abs(a-b))
    base_mean = np.full_like(yte, ytr.mean())
    base_hist = Xte[:, 5]                                       # weighted mean of nearby past patrols
    true_c, pred_c = np.expm1(yte), np.expm1(pred)
    print("\nTest set (future patrols the model never saw):", len(yte))
    print(f"  MAE log-count  NN: {mae(pred,yte):.3f} | baseline 'overall average': {mae(base_mean,yte):.3f}"
          f" | baseline 'nearby past average': {mae(base_hist,yte):.3f}")
    print(f"  Band accuracy  NN: {np.mean(band(pred_c)==band(true_c)):.1%}"
          f" | baseline nearby-past: {np.mean(band(np.expm1(base_hist))==band(true_c)):.1%}")
    print(f"  Within one band NN: {np.mean(np.abs(band(pred_c)-band(true_c))<=1):.1%}")

    out = df.iloc[n:][["Patrol ID", "Location", "Latitude", "Longitude", "date", "Standardized Amount Collected"]].copy()
    out["predicted"] = pred_c.round(0)
    out.to_csv("nn_test_predictions.csv", index=False)
    pickle.dump(model, open("density_model.pkl", "wb"))
    print("\nSaved nn_test_predictions.csv and density_model.pkl")
