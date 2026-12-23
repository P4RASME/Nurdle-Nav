"""Turn the neural network outputs into a sites file the app can read.
Usage: python make_sites.py            (after train_nn.py and predict_workers.py)
Reads : nn_test_predictions.csv, worker_recommendations.csv
Writes: sites_from_nn.csv  (name,lat,lon,count,nn_workers,sensitivity,vehicle_access)
One row per location: latest prediction for each site, top N sites by predicted density.
"""
import pandas as pd

TOP_N = 25   # keep the map readable

dens = pd.read_csv("nn_test_predictions.csv")
work = pd.read_csv("worker_recommendations.csv")
dens["nn_workers"] = work["recommended_workers"].values          # same rows, same order
dens["Location"] = dens["Location"].fillna("Unnamed site").astype(str).str.strip()
dens = dens.sort_values("date").groupby("Location", as_index=False).last()  # latest per site
dens = dens[dens["predicted"] > 0].sort_values("predicted", ascending=False).head(TOP_N)

out = pd.DataFrame({"name": dens["Location"], "lat": dens["Latitude"], "lon": dens["Longitude"],
                    "count": dens["predicted"], "nn_workers": dens["nn_workers"],
                    "sensitivity": 1.0, "vehicle_access": 1})
out.to_csv("sites_from_nn.csv", index=False)
print(f"Wrote sites_from_nn.csv with {len(out)} sites")
print(out.head(10).to_string(index=False))
