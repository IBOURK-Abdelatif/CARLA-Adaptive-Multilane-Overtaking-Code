# Adaptive Multilane Overtaking in CARLA

Code accompanying **Adaptive Multilane Overtaking Using a Route Relative Rule
Based Framework in CARLA**.

The framework represents nearby traffic relative to a reference route, retains
the context of an ongoing overtake, and reassesses outward and return lane
transitions. A tactical layer selects lane and speed references; the vehicle
controller executes those commands in CARLA.

**For experimental results, figures, collision outcomes and performance
comparisons, please refer to the article.** Historical experimental records,
processed datasets, result figures and internal audits are not distributed here.
This repository provides implementation materials, not an independently
reproducible release of the article's numerical results.

## Requirements

The recorded development environment uses Python 3.8.10 and CARLA 0.9.15. Install
the matching CARLA Python API and Town04 map assets separately. CARLA binaries
and map assets are not included.

From this repository's root:

```bat
python -m pip install -r requirements.txt
```

## Run the Model

Start CARLA, then launch a demonstration:

```bat
python tools/run_demo.py --route town04_candidate_006_1000 --profile light --weather morning-clear --seed 42
```

Available profiles are `light`, `medium` and `dense`. Weather presets are
`morning-clear`, `morning-foggy`, `morning-rainy` and `night-clear`.
Route identifiers are listed in `routes/town04/manifest.json`.

Add `--follow-only` to run the same framework with outward overtaking disabled.
Add `--dry-run` to print the launch command without connecting to CARLA.

New run outputs are written under `artifacts/` and are ignored by Git. Running
the supplied snapshot does not guarantee identical historical trajectories or
the exact numerical results reported in the paper.

## Implementation

`src/unified_rule_overtaking/` contains route-relative observation construction,
tactical decisions, session memory and metric helpers. Live runners are under
`src/scripts/`. The retained legacy-named `overtaking` package supplies the PID
controller and executor used by the working runner; it is a runtime dependency.

The files under `routes/town04/` are route geometry and loader inputs, including
the route-qualification structures expected by the existing loader. They are
not driving-evaluation results. Configuration snapshots are under `configs/`;
runtime arguments and source defaults determine a new run's configuration.

## Tests

```bat
python tools/run_tests.py
python tools/check_code_release.py
```

Unit tests use synthetic observations rather than historical experimental logs.
Passing them does not establish driving safety or verify the article's outcomes.

## Article and Citation

Please refer to **Adaptive Multilane Overtaking Using a Route Relative Rule Based
Framework in CARLA** for methodology, results, evaluation scope and limitations.
Author information is provided in `CITATION.cff`. A publication link will be added
when supplied by the authors; no DOI is asserted here.

See `LICENSE` for software reuse terms. Third-party rights remain applicable.
