"""
Nurdle response planner (hackathon MVP)
Inputs : pollution points (lat, lon, density in kg recoverable), budget of people + machines
Outputs: (1) people + machines per site  (2) priority visiting order per team (TSP-style route)

Method
  Allocation : greedy marginal-gain. Repeatedly give one unit (person or machine) to the site
               where it removes the most "cost" (pellets lost + sand removed + labour), until budget is used.
  Priority   : urgency score per site, then team routes = cluster sites into team zones (k-means),
               order each zone by nearest-neighbour weighted by urgency, improved with 2-opt.
All rates marked ASSUMPTION are placeholders - replace with sourced/calibrated values.
"""
import numpy as np
from sklearn.cluster import KMeans

# ---------------- parameters ----------------
PRO_KG_PER_HR      = 0.44   # Trans Carrier: 4.4 t / 10,000 h  (sourced, averaged)
HALF_SAT_KG        = 40.0   # ASSUMPTION: density (kg/site) at which collection rate halves
MACHINE_KG_PER_HR  = 3.0    # ASSUMPTION: pellet kg/h for a trommel/vacuum on a dense beach
MACHINE_SAND_KG_DAY= 2000   # ASSUMPTION: sand/debris removed per machine-day
ESCAPE_PER_DAY     = 0.03   # ASSUMPTION: calibrate so Tyne replay gives ~28% recovery
HOURS_PER_DAY      = 6      # ASSUMPTION: tide-limited working hours
HORIZON_DAYS       = 14
VALUE_PER_KG_LOST  = 92     # placeholder (Toconao cleanup cost/kg) - expose as slider
SAND_COST_PER_KG   = 0.15   # ASSUMPTION
MIN_DENSITY_FOR_MACHINE = 50  # kg: machines below this mostly collect sand

def haversine_km(a, b):
    lat1, lon1, lat2, lon2 = map(np.radians, [a[0], a[1], b[0], b[1]])
    h = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(h))

def site_cost(kg0, people, machines, sens=1.0):
    """Simulate one site for HORIZON_DAYS; return (cost, recovered_kg, sand_kg)."""
    kg, rec, sand = kg0, 0.0, 0.0
    for _ in range(HORIZON_DAYS):
        if kg <= 0.5: break
        eff = kg / (kg + HALF_SAT_KG)                      # diminishing returns
        got = (people*PRO_KG_PER_HR + machines*MACHINE_KG_PER_HR) * HOURS_PER_DAY * eff
        got = min(got, kg)
        kg -= got; rec += got
        sand += machines * MACHINE_SAND_KG_DAY
        kg *= (1 - ESCAPE_PER_DAY)
    lost = kg0 - rec
    return lost*VALUE_PER_KG_LOST*sens + sand*SAND_COST_PER_KG, rec, sand

def allocate(sites, n_people, n_machines):
    n = len(sites)
    P = np.zeros(n, int); M = np.zeros(n, int)
    cost = np.array([site_cost(s["kg"], 0, 0, s.get("sensitivity",1.0))[0] for s in sites])
    for kind, budget in (("machine", n_machines), ("person", n_people)):
        for _ in range(budget):
            best, best_gain = None, 0
            for i, s in enumerate(sites):
                if kind == "machine" and (s["kg"] < MIN_DENSITY_FOR_MACHINE or not s.get("vehicle_access", True)):
                    continue
                p, m = P[i] + (kind == "person"), M[i] + (kind == "machine")
                gain = cost[i] - site_cost(s["kg"], p, m, s.get("sensitivity",1.0))[0]
                if gain > best_gain: best, best_gain = i, gain
            if best is None: break                         # extra units add no value -> unused (anti-overkill)
            if kind == "person": P[best] += 1
            else: M[best] += 1
            cost[best] = site_cost(sites[best]["kg"], P[best], M[best], sites[best].get("sensitivity",1.0))[0]
    return P, M

def urgency(s):
    # pellets at risk of escaping soon, weighted by sensitivity (e.g. seabird colony)
    return s["kg"] * ESCAPE_PER_DAY * s.get("sensitivity", 1.0)

def route(idx, sites, start):
    """Urgency-weighted nearest neighbour + 2-opt. Returns ordered site indices."""
    remaining, order, cur = list(idx), [], start
    while remaining:
        nxt = max(remaining, key=lambda i: urgency(sites[i]) / (1 + haversine_km(cur, (sites[i]["lat"], sites[i]["lon"]))))
        order.append(nxt); remaining.remove(nxt); cur = (sites[nxt]["lat"], sites[nxt]["lon"])
    def length(o):
        pts = [start] + [(sites[i]["lat"], sites[i]["lon"]) for i in o]
        return sum(haversine_km(pts[k], pts[k+1]) for k in range(len(pts)-1))
    # 2-opt only on low-urgency tail so the most urgent sites stay first
    improved = True
    while improved:
        improved = False
        for a in range(1, len(order)-1):
            for b in range(a+1, len(order)):
                new = order[:a] + order[a:b+1][::-1] + order[b+1:]
                if length(new) < length(order) - 1e-9 and urgency(sites[new[0]]) >= urgency(sites[order[0]]) * 0.9:
                    order, improved = new, True
    return order

def plan(sites, n_people, n_machines, n_teams, depot):
    P, M = allocate(sites, n_people, n_machines)
    active = [i for i in range(len(sites)) if P[i] + M[i] > 0]
    coords = np.array([[sites[i]["lat"], sites[i]["lon"]] for i in active])
    k = min(n_teams, len(active))
    labels = KMeans(k, n_init=10, random_state=0).fit_predict(coords) if k > 1 else np.zeros(len(active), int)
    teams = {t: route([active[j] for j in range(len(active)) if labels[j] == t], sites, depot) for t in range(k)}
    return P, M, teams

# ---------------- demo: Tyne-like scenario (approximate coordinates, synthetic densities) ----------------
if __name__ == "__main__":
    sites = [
        dict(name="Littlehaven, South Shields", lat=55.008, lon=-1.432, kg=900, sensitivity=1.5),
        dict(name="Sandhaven, South Shields",   lat=55.003, lon=-1.420, kg=600),
        dict(name="Marsden Bay",                lat=54.977, lon=-1.383, kg=250, sensitivity=2.0, vehicle_access=False),
        dict(name="Tynemouth Longsands",        lat=55.021, lon=-1.423, kg=500),
        dict(name="King Edward's Bay",          lat=55.019, lon=-1.416, kg=180),
        dict(name="Cullercoats",                lat=55.035, lon=-1.432, kg=120),
        dict(name="Whitley Bay",                lat=55.047, lon=-1.443, kg=300),
        dict(name="Seaburn, Sunderland",        lat=54.930, lon=-1.367, kg=80),
        dict(name="Roker, Sunderland",          lat=54.921, lon=-1.364, kg=60),
        dict(name="Blyth beach",                lat=55.115, lon=-1.495, kg=40),
        dict(name="Tyne docks (river edge)",    lat=54.990, lon=-1.450, kg=400, vehicle_access=False),
    ]
    depot = (55.000, -1.440)   # Port of Tyne (approx.)
    P, M, teams = plan(sites, n_people=60, n_machines=4, n_teams=3, depot=depot)

    print(f"{'Site':32s}{'kg':>6s}{'people':>8s}{'machines':>9s}{'recovered':>11s}{'sand_t':>8s}")
    tot_rec = tot_sand = 0
    for i, s in enumerate(sites):
        _, rec, sand = site_cost(s["kg"], P[i], M[i])
        tot_rec += rec; tot_sand += sand
        print(f"{s['name']:32s}{s['kg']:6.0f}{P[i]:8d}{M[i]:9d}{rec:11.0f}{sand/1000:8.1f}")
    print(f"\nUsed {P.sum()}/60 people, {M.sum()}/4 machines | recovered {tot_rec:.0f} kg of {sum(s['kg'] for s in sites)} | sand {tot_sand/1000:.1f} t")
    for t, order in teams.items():
        print(f"Team {t+1} route: depot -> " + " -> ".join(sites[i]["name"] for i in order))

    # comparison: 'send everything evenly'
    n = len(sites); ev_rec = ev_sand = 0
    for i, s in enumerate(sites):
        _, rec, sand = site_cost(s["kg"], 60 // n, 1 if i < 4 else 0)
        ev_rec += rec; ev_sand += sand
    print(f"\nBaseline (even spread): recovered {ev_rec:.0f} kg | sand {ev_sand/1000:.1f} t")
