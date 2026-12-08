"""Find 8 edge ignitions close to the Anaheim network.

From each original edge ignition (B_*), walk toward the centre of the
network's bounding box until the point is within GAP_MILES of the nearest
link. Then report, for the 3 inward directions of each point and the exact
random draws those scenarios receive, when the fire first touches a link
(5-minute steps, as in the simulation) and when it first touches a real road
(non-centroid-connector link).

Usage: python3 place_near_boundary_ignitions.py [GAP_MILES]
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("wf", "wildfire_elliptical_stress_test_anaheim.py")
wf = importlib.util.module_from_spec(spec)
sys.modules["wf"] = wf
spec.loader.exec_module(wf)

GAP_MILES = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
STEP_MILES = 0.005
N_ZONES = 38

lat0 = wf.configure_network(Path("anaheim_nodes.geojson"))
raw = wf.read_tntp_links(Path("Anaheim_net.tntp"))
scale = wf.calibrate_coordinate_scale(raw, wf.NODE_COORDS)
links = wf.build_link_geometry(raw, scale)
origin = np.array([min(x for x, _ in wf.NODE_COORDS.values()),
                   min(y for _, y in wf.NODE_COORDS.values())])
P0 = np.array([link.p0 for link in links])
P1 = np.array([link.p1 for link in links])
is_road = np.array([link.u > N_ZONES and link.v > N_ZONES for link in links])


def distances(p):
    d = P1 - P0
    t = np.clip(np.einsum("ij,ij->i", p - P0, d) / np.einsum("ij,ij->i", d, d), 0, 1)
    return np.linalg.norm(p - (P0 + t[:, None] * d), axis=1)


all_xy = (np.array(list(wf.NODE_COORDS.values())) - origin) * scale
centre = 0.5 * (all_xy.min(0) + all_xy.max(0))
placed = {}
for name, (raw_xy, dirs) in wf.BOUNDARY_IGNITIONS.items():
    p = (np.asarray(raw_xy) - origin) * scale
    u = (centre - p) / np.linalg.norm(centre - p)
    while distances(p).min() > GAP_MILES:
        p = p + STEP_MILES * u
    placed[name.replace("B_", "BNEAR_")] = (p, dirs)

# Register them exactly as the simulation will, so the random draws match.
wf.NEAR_BOUNDARY_IGNITIONS.clear()
for name, (p, dirs) in placed.items():
    wf.NEAR_BOUNDARY_IGNITIONS[name] = (tuple(p / scale + origin), dirs)
cfg = wf.Config()
scenarios = wf.build_scenarios(scale, cfg)
near = [s for s in scenarios if s.ignition_type == "boundary_near"]


def first_touch(scenario, mask):
    for elapsed in np.arange(0.0, 24 * 60 + 1, cfg.time_step_minutes):
        center, a, b, along, cross = wf.ellipse_parameters(scenario, float(elapsed))
        for link, m in zip(links, mask):
            if m and wf.segment_fraction_inside_ellipse(
                    link.p0, link.p1, center, a, b, along, cross) > 0.0:
                return elapsed
    return float("nan")


print(f"GAP = {GAP_MILES} mi; scenario ids {near[0].scenario_id}-{near[-1].scenario_id}")
print(f"{'scenario':20s} {'x_mi':>6s} {'y_mi':>6s} {'gap_any':>8s} {'gap_road':>8s} "
      f"{'touch_any':>9s} {'touch_road':>10s}")
worst = 0.0
for s in near:
    d = distances(s.ignition_xy)
    t_any = first_touch(s, np.ones(len(links), bool))
    t_road = first_touch(s, is_road)
    worst = max(worst, t_any)
    print(f"{s.name:20s} {s.ignition_xy[0]:6.2f} {s.ignition_xy[1]:6.2f} {d.min():8.3f} "
          f"{d[is_road].min():8.3f} {t_any:9.0f} {t_road:10.0f}")
print(f"worst first-touch (any link): {worst:.0f} min")
print("\nNEAR_BOUNDARY_IGNITIONS_LONLAT = {")
for name, (p, dirs) in placed.items():
    x, y = p / scale + origin
    lon, lat = wf.unproject_xy(x, y, lat0)
    print(f'    "{name}": (({lon:.6f}, {lat:.6f}), {dirs!r}),')
print("}")
