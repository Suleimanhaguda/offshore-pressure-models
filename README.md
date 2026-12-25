# Offshore pressure models

Python code for estimating shut-in bottomhole pressure when a gauge stops above the target depth. A second part of the code compares gauge depths and helps choose wells for a further pressure measurement.

## Repeat the field comparisons

Version 1.1.0 adds two commands for the study inputs. Use `python prepare.py` to check the pressure measurements and the exact field assignments, then run `python reproduce.py --out outputs` to refit the models and write the results. These commands need the `inputs` folder from Supplement 3. See [Reproducing the study](REPRODUCING.md) for file definitions, units and checks. The example below runs independently of the study data.

## Try the models

Download and unzip the source, then open a terminal in the folder containing `example.py`. Use a fresh Python environment with NumPy, SciPy and scikit-learn.

```sh
python -m venv .venv
```

In Windows PowerShell, run `.\.venv\Scripts\Activate.ps1`. On macOS or Linux, run `source .venv/bin/activate`. Then run the following commands.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python example.py
python example.py --all
```

The first example fits the regional model to simulated wells and prints a pressure before and after a second measurement. The full example also fits Models 1 to 4 and compares the two well selection rules. It can take several minutes on a CPU. All simulated values come from a fixed random seed.

The study checks used 64-bit Python 3.14.6 on Windows, NumPy 2.4.6, SciPy 1.18.0, scikit-learn 1.7.2, joblib 1.5.3 and threadpoolctl 3.5.0. Other versions can change numerical results.

## What each model estimates

All five models return shut-in bottomhole pressure in MPa. Models 1 to 4 use the same Gulf training wells. Model 5 uses separate training points and requires less information.

| Method | What the code does |
| --- | --- |
| Model 1, physics-guided density | Uses fluid properties and available well history to estimate density below the gauge. It converts density to a pressure rise using the remaining vertical height. |
| Model 2, direct density | Estimates density from the 59 inputs shared by Models 2 to 4 and applies the pressure equation. |
| Model 3, pressure rise | Estimates the pressure rise from those same inputs and adds it to gauge pressure. |
| Model 4, direct pressure | Estimates bottomhole pressure directly from the shared inputs. |
| Model 5, regional density | Uses pressure and depth to estimate density or a correction to the local density. |
| Local pressure gradient | Extends the observed pressure gradient to the target without training a model. |

For density in kg/m³ and height in m, the equation in MPa is `bottomhole pressure = gauge pressure + 9.80665e-6 × mean density × height`. Height is target depth minus gauge depth. All depths in this equation are vertical.

## Use your own prepared points

The public functions are in [study.py](offshore_pressure/study.py). The function `simulated()` in [example.py](example.py) shows the exact structure of the inputs. Supply a list of dictionaries with one point per pressure test. Set aside the true bottomhole pressure and any later measurement before predicting. Keep well families separate when splitting training and test points.

### Model 5

For each well, provide `surface` in MPa, `target` in metres and `upper`, an ordered list of [vertical depth in m, pressure in MPa] pairs. Give at least one pair with a positive depth no greater than half the target depth. List the surface pressure separately.

Training also requires `actual` (measured target pressure in MPa), `group` (field group) and `point` (a pair between 65% and 85% of target depth or `None`). Training must include points with a second measurement.

```python
from offshore_pressure import study

model = study.train_regional(training)
first = study.predict_regional(model, wells)
updated = study.update_regional(model, wells, later)
```

Pass one entry in `later` for each well, in the same order. Use `None` if the measurement is missing. The earlier pressure is then retained. Both functions return arrays named `model5` and `local_gradient`.

### Models 1 to 4

Each point has a unique test ID (`survey`), a well family ID (`family`), a dictionary `x` and a list `extra`. The Gulf input format preserves the field units of the original logs. The distinction between vertical depth and distance along the well matters.

| Field in `x` | Definition |
| --- | --- |
| `depth`, `md` | Target vertical depth and distance along the well to the target, in m |
| `water`, `lat`, `lon` | Water depth in m, latitude and longitude in degrees |
| `hours`, `surface` | Shut-in time in hours and surface pressure in MPa |
| `steps` | Increasing [vertical depth in feet, pressure in psi] pairs down to at most 50% of target depth, excluding the surface |
| `prior` | Earlier production described by `months`, `days`, `oil`, `gas`, `water_prod` and `product`. Use the field units in the BSEE OGOR-A production reports. |

For each entry in `steps`, put [distance along the well in feet, number of measurements, lowest pressure in psi, highest pressure in psi] in `extra`. With one measurement, the two pressures are equal. With repeats, use the median pressure in `steps`.

Supply `history` as a dictionary indexed by test ID. Its 48 fields are listed in [columns.py](offshore_pressure/columns.py). Use the production and earlier well test data available before the pressure test. The fields `last_si`, `last_flow` and `mean_flow` use psi. The example uses the missing value of −1 for each unavailable history field.

Training also requires `original_family`, `field`, `cluster` (field group), `fold` (group of fields held out together), `y` (target pressure in MPa) and `stop` (vertical depth in m and pressure in MPa near 75% of target depth, or [0, 0] when missing). Assign each field, field group and family to a single fold. Use at least three folds for well selection and include enough wells in each training split to represent both light and heavy fluids and both reliability outcomes.

```python
fit = study.train_gulf(training, history)
selector = study.train_selection(training, history)
first = study.predict_gulf(fit, wells, history, selector)
updated = study.update_gulf(fit, eligible_wells, history, later_pairs)
```

The first estimates include `model1` through `model4`, `local_gradient`, `reliability` and, if the selector was fitted, `expected_gain`. To update, use only wells with a measurement between 65% and 85% of target depth. Pass one [vertical depth in m, pressure in MPa] pair per eligible well. The three ways to report Model 1 are `maximum_agreement`, `adjusted_agreement` and `weighted_median`.

### Compare depths and select wells

- `depth_effect(measured, first, second, pressure_a, pressure_b, height_a, height_b)` separates the effect of changing gauge pressure and column height from the effect of revising density. The first three values are measured and estimated bottomhole pressures in MPa. Give gauge pressures in MPa and remaining column heights in m. A positive value means absolute error fell. The function returns both orders of calculation.
- `rank_wells(ids, predictions, budget, rule)` returns indices into the eligible wells. Pass `expected_gain` for the largest expected drop in absolute error or `reliability` for the lowest probability of falling within 10% of measured pressure. Use the same budget for both rules. Ties are resolved by test ID.
- For the study comparison, run each rule separately for wells with depths from well paths (469 of 1,355), wells with reported depths (98 of 206) and wells shared with the regional test (6 of 33). Keep the earlier pressure for wells outside the selection. The expected gain rule was trained with maximum agreement. The weighted median was examined separately.

## Scope

This repository provides the model and analysis code, tests, and a simulated example. It excludes real well records and fitted models. The field analysis starts with prepared study inputs and the original well assignments in Supplement 3. Check performance against local measurements before applying the models to field decisions.
