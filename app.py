"""Streamlit demo:  pip install streamlit folium streamlit-folium pandas scikit-learn
Run: streamlit run app.py   (keep nurdle_planner.py and tyne_sites.csv in the same folder)"""
import pandas as pd, streamlit as st, folium
from streamlit_folium import st_folium
import nurdle_planner as npl
import requests

@st.cache_data(show_spinner=False)
def road_path(a, b):
    """Real road route between two points via the free OSRM server. Returns [(lat,lon),...] or None."""
    try:
        url = (f"https://router.project-osrm.org/route/v1/driving/{a[1]},{a[0]};{b[1]},{b[0]}"
               "?overview=full&geometries=geojson")
        r = requests.get(url, timeout=4).json()
        return [(lat, lon) for lon, lat in r["routes"][0]["geometry"]["coordinates"]]
    except Exception:
        return None

BAND = {"0": 0, "1-30": 15, "31-100": 65, "101-1000": 500, ">1000": 2000}
COLORS = ["red", "blue", "green", "purple", "orange", "darkred", "cadetblue"]

st.set_page_config(layout="wide", page_title="Nurdle Response Planner")
st.title("Nurdle Response Planner")

up = st.sidebar.file_uploader("Sites CSV (name,lat,lon,band or count,...)", type="csv")
import os
default = "sites_from_nn.csv" if os.path.exists("sites_from_nn.csv") else "tyne_sites.csv"
df = pd.read_csv(up) if up else pd.read_csv(default)
st.sidebar.caption(f"Data: {up.name if up else default}")
spill_t   = st.sidebar.slider("Estimated spill on shore (tonnes)", 1.0, 50.0, 5.0)
people    = st.sidebar.slider("People available", 5, 300, 60, 5)
machines  = st.sidebar.slider("Machines available", 0, 20, 4)
teams     = st.sidebar.slider("Teams", 1, 7, 3)
route_mode = st.sidebar.radio("Route lines", ["Roads (needs internet)", "Stop numbers only"])
npl.VALUE_PER_KG_LOST = st.sidebar.slider("Value of 1 kg recovered (£) [policy weight]", 10, 300, 92)
npl.ESCAPE_PER_DAY    = st.sidebar.slider("Daily escape rate [assumption]", 0.0, 0.10, 0.03, 0.005)

# density score -> kg, scaled so total = spill estimate
score = df["count"] if "count" in df else df["band"].astype(str).map(BAND).fillna(0)
df["kg"] = score / max(score.sum(), 1) * spill_t * 1000
sites = [dict(name=r["name"], lat=r["lat"], lon=r["lon"], kg=r["kg"], nn_workers=r.get("nn_workers", None),
              sensitivity=r.get("sensitivity", 1.0), vehicle_access=bool(r.get("vehicle_access", 1)))
         for _, r in df.iterrows() if r["kg"] > 0]
depot = (55.000, -1.440) if default == "tyne_sites.csv" and not up else (float(df["lat"].mean()), float(df["lon"].mean()))

P, M, team_routes = npl.plan(sites, people, machines, teams, depot)

rows, rec_tot, sand_tot = [], 0, 0
for i, s in enumerate(sites):
    _, rec, sand = npl.site_cost(s["kg"], P[i], M[i], s["sensitivity"])
    rec_tot += rec; sand_tot += sand
    rows.append(dict(site=s["name"], kg_on_shore=round(s["kg"]), people=int(P[i]),
                     **({"nn_recommended": int(s["nn_workers"])} if pd.notna(s.get("nn_workers")) else {}),
                     machines=int(M[i]),
                     kg_recovered=round(rec), sand_t=round(sand/1000, 1)))
# baseline: spread evenly
n = len(sites); ev = 0
for i, s in enumerate(sites):
    ev += npl.site_cost(s["kg"], people // n, machines // n, s["sensitivity"])[1]

c1, c2, c3 = st.columns(3)
total = sum(s["kg"] for s in sites)
c1.metric("Recovered (optimised)", f"{rec_tot/1000:.2f} t", f"{(rec_tot-ev)/max(ev,1)*100:+.0f}% vs even spread")
c2.metric("Recovered (even spread)", f"{ev/1000:.2f} t")
c3.metric("Sand / debris removed", f"{sand_tot/1000:.0f} t")

left, right = st.columns([3, 2])
with left:
    m = folium.Map(location=depot, zoom_start=10)
    folium.Marker(depot, tooltip="Depot", icon=folium.Icon(color="black", icon="home")).add_to(m)
    for t, order in team_routes.items():
        col = COLORS[t % len(COLORS)]
        pts = [depot] + [(sites[i]["lat"], sites[i]["lon"]) for i in order]
        if route_mode.startswith("Roads"):
            for a, b in zip(pts[:-1], pts[1:]):
                path = road_path(a, b)
                if path:                                   # draw only real road geometry, never straight lines
                    folium.PolyLine(path, color=col, weight=4, opacity=0.8, tooltip=f"Team {t+1}").add_to(m)
        for k, i in enumerate(order, 1):
            s = sites[i]
            folium.Marker((s["lat"], s["lon"]), icon=folium.DivIcon(
                html=f'<div style="background:{col};color:white;border-radius:50%;width:22px;height:22px;'
                     f'text-align:center;font:bold 12px/22px sans-serif;margin:-11px 0 0 -11px">{k}</div>')).add_to(m)
            folium.CircleMarker((s["lat"], s["lon"]), radius=6 + s["kg"] ** 0.5 / 4, color=col, fill=True,
                                tooltip=f"Team {t+1} stop {k}: {s['name']} | {P[i]} people, {M[i]} machines").add_to(m)
    st_folium(m, height=550, use_container_width=True)
with right:
    st.subheader("Allocation")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader("Priority routes")
    for t, order in team_routes.items():
        tp, tm = sum(int(P[i]) for i in order), sum(int(M[i]) for i in order)
        st.markdown(f"**Team {t+1} ({tp} people, {tm} machines):** "
                    + " → ".join(f"{k}. {sites[i]['name']} ({P[i]}p, {M[i]}m)" for k, i in enumerate(order, 1)))
st.caption("Collection rate from Trans Carrier (4.4 t / 10,000 h). Densities from citizen-science bands, scaled to spill estimate. "
           "Escape rate, machine rates and cost weights are assumptions - adjust in sidebar.")