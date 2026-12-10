# Elliptical wildfire scenarios for road networks

Wildfire scenario generator used in *Progressive hazards can tip dynamical networks under steady
demand* by Shirin Panahi and Debasish Jana (Colorado State University).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25064642.svg)](https://doi.org/10.5281/zenodo.25064642)

Code: doi:10.5281/zenodo.25064642 · Data: doi:10.5281/zenodo.25064710
<!-- TODO: add the journal reference once the paper is published. -->

Each scenario starts from an undamaged road network. A point ignition grows as an ellipse
aligned with the wind, and every five minutes the script records how much of each road
segment lies inside the fire and what share of its capacity remains. The output is a time
series of link capacities, one row per scenario and snapshot. In the paper, these damage
states are the input to the traffic assignment.

| Network | Script | Scenarios | Directed links |
|---|---|---|---|
| Sioux Falls | `sioux_falls/wildfire_elliptical_stress_test.py` | 128 | 76 |
| Anaheim | `anaheim/wildfire_elliptical_stress_test_anaheim.py` | 152 | 914 |

## Model

- **Growth:** elliptical, from a point ignition. Head, flank and backing spread rates are
  0.50, 0.25 and 0.10 mi h⁻¹ (stress-test values, not calibrated to a specific fire).
- **Randomness:** each scenario draws log-normal noise on the spread rates (CV 0.08) and normal
  noise on the heading (s.d. 4°) from a fixed seed (42), so the scenarios are reproducible.
- **Damage:** the fraction of each straight link segment inside the ellipse. The remaining
  capacity multiplier is rounded down to tenths, with at least 0.1 while any part of the link is
  outside the fire. A fully engulfed link is recorded as 0.0001, which marks a blocked road.
- **Time and stopping:** five-minute snapshots. A scenario stops when half of the directed
  links are fully engulfed (38 of 76 in Sioux Falls, 457 of 914 in Anaheim).
- **Ignitions:** 21 points (13 original locations and 8 in the middle of the network). Boundary
  points spread in three inward directions, interior points in all eight compass directions.
  Anaheim uses the same points mapped onto its own extent, plus 8 points near the edge of the
  network (24 extra scenarios). `anaheim/place_near_boundary_ignitions.py` shows how they were
  placed; their coordinates are already in the script.

The growth follows the elliptical fire-shape models of Van Wagner (1969), Anderson (1982) and
Richards (1990).

## Run

Python 3.10 or later.

```bash
pip install -r requirements.txt

cd sioux_falls
python wildfire_elliptical_stress_test.py              # about 20 s

cd ../anaheim
python wildfire_elliptical_stress_test_anaheim.py      # about 2.5 min
```

Options: `--no-plots` skips the per-scenario figures, `--scenario IGN_C_NE` runs one scenario
(repeatable), `--deterministic` turns off the random perturbations, and `--head-speed-mph`,
`--flank-speed-mph`, `--backing-speed-mph` and `--time-step-minutes` change the settings. Run
with `--help` for the full list.

## Output (`wildfire_outputs/`)

| File | Content |
|---|---|
| `wildfire_elliptical_timeseries.csv` | One row per scenario and five-minute snapshot: elapsed time, fire geometry, number of fully engulfed links, and the capacity multiplier of every link (`edge_<i>_cap`). |
| `wildfire_elliptical_scenario_summary.csv` | One row per scenario: ignition type, direction, spread rates, stop time. |
| `wildfire_edge_mapping.csv` | Order of the links in the `edge_<i>_cap` columns (from and to node, length). |
| `<scenario>_progression.png` | Snapshots of the fire over the network (unless `--no-plots`). |

With the default settings the scripts reproduce the paper's scenario files exactly. The paper's
scenario files are archived on Zenodo, doi:10.5281/zenodo.25064710
(https://doi.org/10.5281/zenodo.25064710).

## Data sources

The network files (`*_net.tntp`) and Anaheim node coordinates (`anaheim_nodes.geojson`) are from
the Transportation Networks for Research repository,
https://github.com/bstabler/TransportationNetworks. Please cite that repository if you use them.
The Sioux Falls node coordinates are in the script.

## License

MIT (see [LICENSE](LICENSE)) for the code. The network files keep the terms of their source.
