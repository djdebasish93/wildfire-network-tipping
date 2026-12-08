#!/usr/bin/env python3
"""Minute-based elliptical wildfire stress testing for Anaheim (adapted from the
Sioux Falls script; see "Anaheim adaptation" below).

The script is self-contained: it needs only the TNTP network file (and, for
Anaheim, the node coordinates).

Core model
----------
* Every scenario begins from a fresh, undamaged 76-link directed network.
* A point ignition grows as an asymmetric, wind-aligned ellipse.
* Link exposure is the exact fraction of its straight segment inside the ellipse.
* Remaining capacity is quantized in 0.1 increments.
* A scenario stops as soon as at least 38 directed links are fully engulfed.
* The original 13 unique ignition locations are retained, with eight additional
  middle-network point ignitions (21 total).
* Boundary ignitions use three inward directions; interior ignitions use all
  eight compass directions, producing 128 fresh-network scenarios.

The default spread rates are configurable stress-test assumptions, not a
site-calibrated fire forecast: 0.50 mph head, 0.25 mph flank, 0.10 mph backing.

Anaheim adaptation
------------------
Only the network-specific inputs differ from the Sioux Falls script; the fire
model, spread rates, time step, randomization and capacity quantization are
unchanged.

* Node coordinates come from ``anaheim_nodes.geojson`` (lon/lat, from the
  TransportationNetworks repository), projected to local planar metres.
* Anaheim TNTP lengths are in feet and are converted to miles on read.
* The 21 ignition points keep their relative positions within the network's
  bounding box (the Sioux Falls points are mapped onto Anaheim's extent).
* The stop rule keeps its meaning: half of all directed links engulfed
  (38/76 in Sioux Falls, 457/914 in Anaheim).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


# Sioux Falls drawing coordinates, kept only to define the relative ignition
# positions that are mapped onto Anaheim.
SIOUX_FALLS_NODE_COORDS = {
    1: (50000, 510000), 2: (320000, 510000), 3: (50000, 440000),
    4: (130000, 440000), 5: (220000, 440000), 6: (320000, 440000),
    7: (420000, 380000), 8: (320000, 380000), 9: (220000, 380000),
    10: (220000, 320000), 11: (130000, 320000), 12: (50000, 320000),
    13: (50000, 50000), 14: (130000, 190000), 15: (220000, 190000),
    16: (320000, 320000), 17: (320000, 260000), 18: (420000, 320000),
    19: (320000, 190000), 20: (320000, 50000), 21: (220000, 50000),
    22: (220000, 130000), 23: (130000, 130000), 24: (130000, 50000),
}

# The original eight boundary anchors. Directions are restricted to inward-facing
# sectors so the head fire does not immediately leave the study network.
SIOUX_FALLS_BOUNDARY_IGNITIONS = {
    "B_N": ((235000, 510000), ("SE", "S", "SW")),
    "B_S":  ((235000,  50000), ("NE", "N", "NW")),
    "B_E":  ((420000, 280000), ("NW", "W", "SW")),
    "B_W":  (( 50000, 280000), ("NE", "E", "SE")),
    "B_NE": ((420000, 510000), ("W", "SW", "S")),
    "B_NW": (( 50000, 510000), ("E", "SE", "S")),
    "B_SE": ((420000,  50000), ("W", "NW", "N")),
    "B_SW": (( 50000,  50000), ("E", "NE", "N")),
}

# The original five interior locations plus eight new middle-network locations.
# All eight compass directions are simulated from every interior ignition.
SIOUX_FALLS_INTERIOR_IGNITIONS = {
    "C":(220000, 260000),
    "W": (130000, 260000),
    "E": (320000, 260000),
    "N": (220000, 380000),
    "S": (220000, 130000),
    "MID_NW": (130000, 320000),
    "MID_N":  (220000, 320000),
    "MID_NE": (320000, 320000),
    "MID_W":  (175000, 260000),
    "MID_E":  (270000, 260000),
    "MID_SW": (130000, 190000),
    "MID_S":  (220000, 190000),
    "MID_SE": (320000, 190000),
}

DIRECTIONS_DEG = {
    "E": 0.0, "NE": 45.0, "N": 90.0, "NW": 135.0,
    "W": 180.0, "SW": 225.0, "S": 270.0, "SE": 315.0,
}

# Eight extra edge ignitions placed just outside the outermost links, so the
# fire reaches the network within 30 minutes (the bounding-box edge points
# above can sit up to 1.8 miles from the nearest link in Anaheim). Found with
# place_near_boundary_ignitions.py; same inward directions as the B_ points.
# They are simulated after all other scenarios so the random draws of the
# original 128 scenarios are unchanged.
# Gap to the nearest link is 0.05 mile; first link touched after 10-20 min.
NEAR_BOUNDARY_IGNITIONS_LONLAT: Dict[str, Tuple[Tuple[float, float], Tuple[str, ...]]] = {
    "BNEAR_N":  ((-117.911874, 33.865007), ("SE", "S", "SW")),
    "BNEAR_S":  ((-117.911874, 33.770179), ("NE", "N", "NW")),
    "BNEAR_E":  ((-117.830770, 33.814115), ("NW", "W", "SW")),
    "BNEAR_W":  ((-117.994024, 33.814115), ("NE", "E", "SE")),
    "BNEAR_NE": ((-117.847477, 33.854413), ("W", "SW", "S")),
    "BNEAR_NW": ((-117.998978, 33.868623), ("E", "SE", "S")),
    "BNEAR_SE": ((-117.830063, 33.762920), ("W", "NW", "N")),
    "BNEAR_SW": ((-117.990619, 33.764838), ("E", "NE", "N")),
}

# Filled by configure_network() with Anaheim planar coordinates (metres).
NODE_COORDS: Dict[int, Tuple[float, float]] = {}
BOUNDARY_IGNITIONS: Dict[str, Tuple[Tuple[float, float], Tuple[str, ...]]] = {}
INTERIOR_IGNITIONS: Dict[str, Tuple[float, float]] = {}
NEAR_BOUNDARY_IGNITIONS: Dict[str, Tuple[Tuple[float, float], Tuple[str, ...]]] = {}

EARTH_RADIUS_METRES = 6371008.8
FEET_PER_MILE = 5280.0


def project_lonlat(lon: float, lat: float, lat0_radians: float) -> Tuple[float, float]:
    """Local equirectangular projection to planar metres."""
    return (math.radians(lon) * EARTH_RADIUS_METRES * math.cos(lat0_radians),
            math.radians(lat) * EARTH_RADIUS_METRES)


def unproject_xy(x: float, y: float, lat0_radians: float) -> Tuple[float, float]:
    """Inverse of project_lonlat."""
    return (math.degrees(x / (EARTH_RADIUS_METRES * math.cos(lat0_radians))),
            math.degrees(y / EARTH_RADIUS_METRES))


def configure_network(node_file: Path) -> float:
    """Load projected node coordinates and map the ignition layout onto them.

    Lon/lat are projected with a local equirectangular projection about the
    mean latitude, which is accurate to well under 0.1% over Anaheim's extent.
    Each Sioux Falls ignition is placed at the same fractional position within
    the new network's bounding box, with the same allowed directions.
    """
    features = json.loads(node_file.read_text(encoding="utf-8"))["features"]
    lonlat = {int(f["properties"]["id"]): f["geometry"]["coordinates"] for f in features}
    lat0 = math.radians(float(np.mean([lat for _, lat in lonlat.values()])))
    NODE_COORDS.clear()
    for node, (lon, lat) in lonlat.items():
        NODE_COORDS[node] = project_lonlat(lon, lat, lat0)

    def bbox(coords):
        xs = [x for x, _ in coords]
        ys = [y for _, y in coords]
        return min(xs), max(xs), min(ys), max(ys)

    sx0, sx1, sy0, sy1 = bbox(SIOUX_FALLS_NODE_COORDS.values())
    nx0, nx1, ny0, ny1 = bbox(NODE_COORDS.values())

    def remap(xy):
        fx = (xy[0] - sx0) / (sx1 - sx0)
        fy = (xy[1] - sy0) / (sy1 - sy0)
        return (nx0 + fx * (nx1 - nx0), ny0 + fy * (ny1 - ny0))

    BOUNDARY_IGNITIONS.clear()
    for name, (xy, directions) in SIOUX_FALLS_BOUNDARY_IGNITIONS.items():
        BOUNDARY_IGNITIONS[name] = (remap(xy), directions)
    INTERIOR_IGNITIONS.clear()
    for name, xy in SIOUX_FALLS_INTERIOR_IGNITIONS.items():
        INTERIOR_IGNITIONS[name] = remap(xy)
    NEAR_BOUNDARY_IGNITIONS.clear()
    for name, ((lon, lat), directions) in NEAR_BOUNDARY_IGNITIONS_LONLAT.items():
        NEAR_BOUNDARY_IGNITIONS[name] = (project_lonlat(lon, lat, lat0), directions)
    return lat0


@dataclass(frozen=True)
class Config:
    time_step_minutes: float = 5.0
    # Safety horizon only; normal termination occurs at the link target (set in main).
    max_duration_minutes: float = 10.0 * 24.0 * 60.0
    head_speed_mph: float = 0.50
    flank_speed_mph: float = 0.25
    backing_speed_mph: float = 0.10
    capacity_increment: float = 0.10
    min_capacity: float = 0.0001
    inoperative_link_target: int = 38
    full_engulfment_tolerance: float = 1e-9
    randomize_spread: bool = True
    speed_cv: float = 0.08
    direction_sd_degrees: float = 4.0
    random_seed: int = 42
    plot_max_panels: int = 25
    plot_dpi: int = 220


@dataclass(frozen=True)
class LinkGeometry:
    u: int
    v: int
    length_miles: float
    p0: np.ndarray
    p1: np.ndarray


@dataclass(frozen=True)
class Scenario:
    scenario_id: int
    name: str
    ignition_name: str
    ignition_type: str
    ignition_xy: np.ndarray
    nominal_direction: str
    direction_degrees: float
    head_speed_mph: float
    flank_speed_mph: float
    backing_speed_mph: float


def read_tntp_links(
    net_file: Path, miles_per_length_unit: float = 1.0 / FEET_PER_MILE
) -> List[Tuple[int, int, float]]:
    """Read (tail, head, length_miles) in the exact TNTP link order."""
    rows: List[Tuple[int, int, float]] = []
    for line in net_file.read_text(encoding="utf-8").splitlines():
        fields = line.strip().rstrip(";").split()
        if len(fields) >= 4 and fields[0].isdigit() and fields[1].isdigit():
            rows.append((int(fields[0]), int(fields[1]),
                         float(fields[3]) * miles_per_length_unit))
    if not rows:
        raise ValueError(f"No link records found in {net_file}")
    return rows


def calibrate_coordinate_scale(
    raw_links: Sequence[Tuple[int, int, float]],
    node_coords: Mapping[int, Tuple[float, float]],
) -> float:
    """Robust global conversion from drawing units to miles.

    Sioux Falls' tabulated link lengths are not perfectly proportional to the
    schematic drawing. The median link-wise ratio avoids a few large geometric
    distortions dominating the conversion.
    """
    ratios = []
    for u, v, length_miles in raw_links:
        drawing_length = math.dist(node_coords[u], node_coords[v])
        if drawing_length > 0:
            ratios.append(length_miles / drawing_length)
    if not ratios:
        raise ValueError("Cannot calibrate coordinate scale from zero-length links")
    return float(np.median(ratios))


def build_link_geometry(
    raw_links: Sequence[Tuple[int, int, float]], scale_miles_per_unit: float
) -> List[LinkGeometry]:
    origin = np.array([min(x for x, _ in NODE_COORDS.values()),
                       min(y for _, y in NODE_COORDS.values())], dtype=float)
    result = []
    for u, v, length_miles in raw_links:
        p0 = (np.asarray(NODE_COORDS[u], dtype=float) - origin) * scale_miles_per_unit
        p1 = (np.asarray(NODE_COORDS[v], dtype=float) - origin) * scale_miles_per_unit
        result.append(LinkGeometry(u, v, length_miles, p0, p1))
    return result


def build_scenarios(scale: float, cfg: Config) -> List[Scenario]:
    """Create boundary/inward and interior/all-direction scenarios reproducibly."""
    origin = np.array([min(x for x, _ in NODE_COORDS.values()),
                       min(y for _, y in NODE_COORDS.values())], dtype=float)
    rng = np.random.default_rng(cfg.random_seed)
    scenarios: List[Scenario] = []
    scenario_id = 0
    ignition_specs = []
    for ignition_name, (raw_xy, allowed_directions) in BOUNDARY_IGNITIONS.items():
        ignition_specs.append((ignition_name, "boundary", raw_xy, allowed_directions))
    for ignition_name, raw_xy in INTERIOR_IGNITIONS.items():
        ignition_specs.append((ignition_name, "interior", raw_xy, tuple(DIRECTIONS_DEG)))
    for ignition_name, (raw_xy, allowed_directions) in NEAR_BOUNDARY_IGNITIONS.items():
        ignition_specs.append((ignition_name, "boundary_near", raw_xy, allowed_directions))

    for ignition_name, ignition_type, raw_xy, allowed_directions in ignition_specs:
        ignition_xy = (np.asarray(raw_xy, dtype=float) - origin) * scale
        for direction_name in allowed_directions:
            nominal_degrees = DIRECTIONS_DEG[direction_name]
            if cfg.randomize_spread:
                multiplier = float(rng.lognormal(
                    mean=-0.5 * math.log1p(cfg.speed_cv ** 2),
                    sigma=math.sqrt(math.log1p(cfg.speed_cv ** 2)),
                ))
                direction_degrees = nominal_degrees + float(
                    rng.normal(0.0, cfg.direction_sd_degrees)
                )
            else:
                multiplier = 1.0
                direction_degrees = nominal_degrees
            scenarios.append(Scenario(
                scenario_id=scenario_id,
                name=f"IGN_{ignition_name}_{direction_name}",
                ignition_name=ignition_name,
                ignition_type=ignition_type,
                ignition_xy=ignition_xy.copy(),
                nominal_direction=direction_name,
                direction_degrees=direction_degrees,
                head_speed_mph=cfg.head_speed_mph * multiplier,
                flank_speed_mph=cfg.flank_speed_mph * multiplier,
                backing_speed_mph=cfg.backing_speed_mph * multiplier,
            ))
            scenario_id += 1
    return scenarios


def ellipse_parameters(scenario: Scenario, elapsed_minutes: float):
    """Return center, semi-major, semi-minor, heading unit vectors.

    The ignition stays between the downwind and backing ends. At elapsed time t,
    the head is head_speed*t downwind and the back is backing_speed*t upwind.
    """
    hours = elapsed_minutes / 60.0
    theta = math.radians(scenario.direction_degrees)
    along = np.array([math.cos(theta), math.sin(theta)])
    cross = np.array([-math.sin(theta), math.cos(theta)])
    head = scenario.head_speed_mph * hours
    back = scenario.backing_speed_mph * hours
    semi_major = 0.5 * (head + back)
    semi_minor = scenario.flank_speed_mph * hours
    center = scenario.ignition_xy + 0.5 * (head - back) * along
    return center, semi_major, semi_minor, along, cross


def segment_fraction_inside_ellipse(
    p0: np.ndarray,
    p1: np.ndarray,
    center: np.ndarray,
    semi_major: float,
    semi_minor: float,
    along: np.ndarray,
    cross: np.ndarray,
) -> float:
    """Exact fraction of a line segment inside a rotated ellipse."""
    if semi_major <= 0.0 or semi_minor <= 0.0:
        return 0.0
    q0 = p0 - center
    delta = p1 - p0
    x0, dx = float(q0 @ along), float(delta @ along)
    y0, dy = float(q0 @ cross), float(delta @ cross)
    a2, b2 = semi_major * semi_major, semi_minor * semi_minor
    qa = dx * dx / a2 + dy * dy / b2
    qb = 2.0 * (x0 * dx / a2 + y0 * dy / b2)
    qc = x0 * x0 / a2 + y0 * y0 / b2 - 1.0

    if qa <= 1e-15:
        return 1.0 if qc <= 0.0 else 0.0
    discriminant = qb * qb - 4.0 * qa * qc
    if discriminant < 0.0:
        return 1.0 if qc <= 0.0 else 0.0
    root = math.sqrt(max(0.0, discriminant))
    r0 = (-qb - root) / (2.0 * qa)
    r1 = (-qb + root) / (2.0 * qa)
    inside_start = max(0.0, min(r0, r1))
    inside_end = min(1.0, max(r0, r1))
    return float(max(0.0, inside_end - inside_start))


def burned_fraction_to_capacity(fraction: np.ndarray, cfg: Config) -> np.ndarray:
    """Quantize remaining capacity downward to 0.1 increments."""
    fraction = np.clip(np.asarray(fraction, dtype=float), 0.0, 1.0)
    capacity = np.ones_like(fraction)
    touched = fraction > cfg.full_engulfment_tolerance
    capacity[touched] = (
        np.floor((1.0 - fraction[touched] + 1e-12) / cfg.capacity_increment)
        * cfg.capacity_increment
    )
    fully_burned = fraction >= 1.0 - cfg.full_engulfment_tolerance
    capacity[fully_burned] = cfg.min_capacity
    intermediate = touched & ~fully_burned
    capacity[intermediate] = np.maximum(cfg.capacity_increment, capacity[intermediate])
    return np.round(capacity, 10)


def simulate_scenario(
    scenario: Scenario, links: Sequence[LinkGeometry], cfg: Config
) -> pd.DataFrame:
    """Run one fresh-network scenario until the link target is engulfed or time expires."""
    records = []
    times = np.arange(
        0.0, cfg.max_duration_minutes + 0.5 * cfg.time_step_minutes,
        cfg.time_step_minutes,
    )
    for step, elapsed in enumerate(times):
        center, a, b, along, cross = ellipse_parameters(scenario, float(elapsed))
        burn = np.fromiter((
            segment_fraction_inside_ellipse(
                link.p0, link.p1, center, a, b, along, cross
            ) for link in links
        ), dtype=float, count=len(links))
        capacity = burned_fraction_to_capacity(burn, cfg)
        engulfed = burn >= 1.0 - cfg.full_engulfment_tolerance
        row = {
            "scenario_id": scenario.scenario_id,
            "scenario_name": scenario.name,
            "ignition_name": scenario.ignition_name,
            "ignition_type": scenario.ignition_type,
            "nominal_direction": scenario.nominal_direction,
            "actual_direction_degrees": scenario.direction_degrees,
            "head_speed_mph": scenario.head_speed_mph,
            "flank_speed_mph": scenario.flank_speed_mph,
            "backing_speed_mph": scenario.backing_speed_mph,
            "time_step": step,
            "elapsed_minutes": float(elapsed),
            "ellipse_center_x_miles": center[0],
            "ellipse_center_y_miles": center[1],
            "ellipse_semi_major_miles": a,
            "ellipse_semi_minor_miles": b,
            "touched_links": int(np.count_nonzero(burn > 0.0)),
            "fully_engulfed_links": int(engulfed.sum()),
            "stop_threshold_reached": int(engulfed.sum() >= cfg.inoperative_link_target),
        }
        for j, link in enumerate(links, start=1):
            row[f"edge_{j}_u"] = link.u
            row[f"edge_{j}_v"] = link.v
            row[f"edge_{j}_burnfrac"] = burn[j - 1]
            row[f"edge_{j}_cap"] = capacity[j - 1]
        records.append(row)
        if engulfed.sum() >= cfg.inoperative_link_target:
            break
    return pd.DataFrame.from_records(records)


def _capacity_color(capacity: float):
    if capacity >= 1.0:
        return "#d0d0d0", 1.0
    if capacity <= 0.001:
        return "#5a0000", 3.2
    cmap = plt.get_cmap("YlOrRd")
    return cmap(1.0 - capacity), 1.4 + 1.6 * (1.0 - capacity)


def plot_scenario_progression(
    scenario: Scenario,
    links: Sequence[LinkGeometry],
    results: pd.DataFrame,
    cfg: Config,
    output_file: Path,
) -> None:
    """Plot fire perimeter and link degradation together through time."""
    n = len(results)
    indices = np.unique(np.linspace(0, n - 1, min(n, cfg.plot_max_panels)).round().astype(int))
    cols = min(5, len(indices))
    rows = math.ceil(len(indices) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows), squeeze=False)
    flat_axes = axes.ravel()
    angles = np.linspace(0.0, 2.0 * math.pi, 241)

    all_points = np.vstack([[link.p0, link.p1] for link in links])
    padding = 0.8
    bounds = (all_points[:, 0].min() - padding, all_points[:, 0].max() + padding,
              all_points[:, 1].min() - padding, all_points[:, 1].max() + padding)

    for ax, result_index in zip(flat_axes, indices):
        record = results.iloc[int(result_index)]
        elapsed = float(record["elapsed_minutes"])
        center, a, b, along, cross = ellipse_parameters(scenario, elapsed)
        caps = np.array([record[f"edge_{j}_cap"] for j in range(1, len(links) + 1)])
        for cap, link in zip(caps, links):
            color, width = _capacity_color(float(cap))
            ax.plot([link.p0[0], link.p1[0]], [link.p0[1], link.p1[1]],
                    color=color, linewidth=width, solid_capstyle="round", zorder=2)
        if a > 0 and b > 0:
            perimeter = (center[:, None] + a * along[:, None] * np.cos(angles)
                         + b * cross[:, None] * np.sin(angles))
            ax.fill(perimeter[0], perimeter[1], color="#ff6b35", alpha=0.16, zorder=1)
            ax.plot(perimeter[0], perimeter[1], color="#e63900", linewidth=1.6, zorder=3)
        ax.scatter(*scenario.ignition_xy, marker="*", s=70, color="black", zorder=4)
        ax.arrow(scenario.ignition_xy[0], scenario.ignition_xy[1],
                 0.8 * along[0], 0.8 * along[1], width=0.025,
                 head_width=0.20, color="#0066cc", zorder=5, length_includes_head=True)
        ax.set_title(f"{elapsed:g} min | inoperative: "
                     f"{int(record['fully_engulfed_links'])}/{len(links)}")
        ax.set_xlim(bounds[0], bounds[1]); ax.set_ylim(bounds[2], bounds[3])
        ax.set_aspect("equal"); ax.axis("off")
    for ax in flat_axes[len(indices):]:
        ax.axis("off")
    legend = [
        Line2D([0], [0], color="#e63900", lw=2, label="Fire perimeter"),
        Line2D([0], [0], color="#d0d0d0", lw=3, label="100% capacity"),
        Line2D([0], [0], color=plt.get_cmap("YlOrRd")(0.6), lw=3, label="Reduced capacity"),
        Line2D([0], [0], color="#5a0000", lw=4, label="Fully engulfed/inoperative"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4)
    fig.suptitle(
        f"{scenario.name}: elliptical wildfire and directed-link inoperation\n"
        f"head={scenario.head_speed_mph:.2f}, flank={scenario.flank_speed_mph:.2f}, "
        f"back={scenario.backing_speed_mph:.2f} mph",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    fig.savefig(output_file, dpi=cfg.plot_dpi, bbox_inches="tight")
    plt.close(fig)



def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net-file", type=Path, default=Path("Anaheim_net.tntp"))
    parser.add_argument("--node-file", type=Path, default=Path("anaheim_nodes.geojson"))
    parser.add_argument("--miles-per-length-unit", type=float, default=1.0 / FEET_PER_MILE,
                        help="TNTP length unit conversion (Anaheim lengths are feet)")
    parser.add_argument("--inoperative-fraction", type=float, default=0.5,
                        help="Stop when this fraction of directed links is engulfed")
    parser.add_argument("--output-dir", type=Path, default=Path("wildfire_outputs"))
    parser.add_argument("--time-step-minutes", type=float, default=5.0)
    parser.add_argument("--max-duration-minutes", type=float, default=10.0 * 24.0 * 60.0)
    parser.add_argument("--head-speed-mph", type=float, default=0.50)
    parser.add_argument("--flank-speed-mph", type=float, default=0.25)
    parser.add_argument("--backing-speed-mph", type=float, default=0.10)
    parser.add_argument("--deterministic", action="store_true",
                        help="Disable reproducible speed and direction perturbations")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--scenario", action="append", default=[],
                        help="Run only named scenario(s), e.g. IGN_C_NE; repeat as needed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        time_step_minutes=args.time_step_minutes,
        max_duration_minutes=args.max_duration_minutes,
        head_speed_mph=args.head_speed_mph,
        flank_speed_mph=args.flank_speed_mph,
        backing_speed_mph=args.backing_speed_mph,
        randomize_spread=not args.deterministic,
    )
    if cfg.time_step_minutes <= 0:
        raise ValueError("time_step_minutes must be positive")
    if min(cfg.head_speed_mph, cfg.flank_speed_mph, cfg.backing_speed_mph) <= 0:
        raise ValueError("All spread speeds must be positive")
    started = time.time()
    configure_network(args.node_file)
    raw_links = read_tntp_links(args.net_file, args.miles_per_length_unit)
    missing_nodes = {n for u, v, _ in raw_links for n in (u, v)} - set(NODE_COORDS)
    if missing_nodes:
        raise ValueError(f"Nodes without coordinates: {sorted(missing_nodes)}")
    cfg = replace(cfg, inoperative_link_target=math.ceil(
        args.inoperative_fraction * len(raw_links)))
    print(f"Loaded {len(raw_links)} directed links; stop at "
          f"{cfg.inoperative_link_target} engulfed links")
    scale = calibrate_coordinate_scale(raw_links, NODE_COORDS)
    links = build_link_geometry(raw_links, scale)
    scenarios = build_scenarios(scale, cfg)
    if args.scenario:
        requested = set(args.scenario)
        scenarios = [scenario for scenario in scenarios if scenario.name in requested]
        missing = requested - {scenario.name for scenario in scenarios}
        if missing:
            raise ValueError(f"Unknown scenario name(s): {sorted(missing)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Coordinate calibration: {scale:.8g} mile per drawing unit")
    print(f"Running {len(scenarios)} fresh-network scenarios at {cfg.time_step_minutes:g}-minute steps")

    all_results = []
    summaries = []
    for number, scenario in enumerate(scenarios, start=1):
        result = simulate_scenario(scenario, links, cfg)
        all_results.append(result)
        final = result.iloc[-1]
        summaries.append({
            "scenario_id": scenario.scenario_id,
            "scenario_name": scenario.name,
            "ignition_type": scenario.ignition_type,
            "steps_generated": len(result),
            "stop_time_minutes": final["elapsed_minutes"],
            "fully_engulfed_links": int(final["fully_engulfed_links"]),
            "threshold_reached": int(final["stop_threshold_reached"]),
            "actual_direction_degrees": scenario.direction_degrees,
            "head_speed_mph": scenario.head_speed_mph,
            "flank_speed_mph": scenario.flank_speed_mph,
            "backing_speed_mph": scenario.backing_speed_mph,
        })
        if not args.no_plots:
            plot_scenario_progression(
                scenario, links, result, cfg,
                args.output_dir / f"{scenario.name}_progression.png",
            )
        print(f"[{number:02d}/{len(scenarios):02d}] {scenario.name}: "
              f"t={final['elapsed_minutes']:.0f} min, "
              f"inoperative={int(final['fully_engulfed_links'])}/{len(links)}")

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(args.output_dir / "wildfire_elliptical_timeseries.csv", index=False)
    pd.DataFrame(summaries).to_csv(
        args.output_dir / "wildfire_elliptical_scenario_summary.csv", index=False
    )
    mapping = pd.DataFrame({
        "edge_index": np.arange(1, len(links) + 1),
        "init_node": [link.u for link in links],
        "term_node": [link.v for link in links],
        "tntp_length_miles": [link.length_miles for link in links],
    })
    mapping.to_csv(args.output_dir / "wildfire_edge_mapping.csv", index=False)
    print(f"Completed in {(time.time() - started):.1f} seconds. Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
