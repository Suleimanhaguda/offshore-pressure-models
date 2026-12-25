# Repeating the pressure study

The prepared points in Supplement 3 reproduce the main comparisons without a new download. The public repository contains the code and instructions. The paper and Supplement 1 describe the five models and the physical equations. The Excel workbook in Supplement 2 gives the reference results.

## Run the analysis

Extract the ZIP file first. In the folder that contains `prepare.py` and `inputs`, open a terminal. Use the same Python environment throughout. The analysis used 64-bit Python 3.14.6 on Windows, NumPy 2.4.6, SciPy 1.18.0, scikit-learn 1.7.2, joblib 1.5.3 and threadpoolctl 3.5.0. A different version or training order may change predictions.

```text
python -m pip install -r requirements.txt
python -m unittest -v
python prepare.py
python reproduce.py --out outputs
```

The last command refits the five models and the well selection rule. It can take several minutes. Choose a new folder name for each run. If the inputs are elsewhere, add `--inputs PATH` to each of the last two commands. The scripts read local inputs and leave them unchanged.

## Which wells went into each model

Keep identifiers as text, including leading zeros. Each test has a unique key called `survey`. In the main Gulf study, `assignment.csv` lists the training and test points in the order used for analysis. Well identifiers with the same first ten digits belong to one family. Fields linked by a family share a field group, recorded as `cluster`. The original split keeps families together even when the years overlap. It is included explicitly to avoid choosing a new split.

| Training set | Fields | Families | Points |
| --- | ---: | ---: | ---: |
| 1 | 51 | 161 | 223 |
| 2 | 46 | 156 | 206 |
| 3 | 36 | 130 | 152 |
| 4 | 33 | 106 | 138 |
| 5 | 42 | 109 | 124 |
| Total | 208 | 662 | 843 |

The file uses 1 to 5. The Python and JSON files use 0 to 4. The function `field_fold` in `prepare.py` recreates the assignment from each field group identifier. For each set, the other four supply the training points used to estimate the gain from a further measurement. All 843 training points then enter the fit for the 1,701 other wells.

The three groups for well selection contain 1,455 wells with well paths, 212 with reported depths and 34 shared with the regional test. A pressure was available near 75% of target depth in 1,355, 206 and 33 wells, respectively. Each rule selects 469, 98 and 6 wells from those groups. Ties are resolved by the test key. The two rules are compared at the same budget and with the same reporting rule.

The 3,623 points in `cutoff.csv` include the 843 training points. The stored reference pressure and reliability score were obtained with each point's group left out. The script checks the cutoff against the recorded pressures. This check starts from the saved estimates for those 3,623 points. The fits for the main test wells use the original training inputs. The separate field check excludes all field groups used either for training or for choosing the cutoff.

## From measurements to model inputs

- Table 1 identifies the source records. The starting data here include vertical depths derived from reported depths or the well paths, well properties and earlier production and well test summaries. The scripts start after matching these public records to pressure tests.
- `stations.json` lists the Gulf stations in order of depth. Each entry contains distance along the well in feet, vertical depth in feet and the pressures in psi at that station. The script takes the median at each depth and checks the spread at the surface and target. It uses 0.3048 m per foot and 0.006894757293168 MPa per psi.
- `prepare.py` checks every station used in the main analysis against the prepared inputs. It rebuilds the five training sets and verifies the pressures from the surface to 50% of target depth, the targets, and the additional measurements from 65% to 85%. Add `--out checked` to write the four checked Gulf files. The numerical precision of the original inputs is preserved.
- `gulf_train.json` includes the measured pressure for training and the pressure near 75% when available. `gulf_test.json` contains only the early measurements and well properties. `history.csv` supplies the 48 earlier well and production inputs in the order specified in `offshore_pressure/columns.py`. A missing history value is recorded as −1.
- `gulf_later.json` gives the count of available stations in the range and the depth and pressure nearest 65%, 75% and 85% of the target. Their keys are `shallower`, `normal` and `deeper`. A pair of zeros indicates that no station was available. For equal differences in depth, the smaller depth was used. Only the 678 wells with at least two stations enter the depth comparison.
- `north_test.json` and `north_later.json` contain four profiles from two North Sea wells. Model 1 uses no well history there. `region_train.json` holds the separate Model 5 training points. `region_test.json` and `region_later.json` cover 354 other Gulf wells and 91 onshore wells. These sets overlap with the main Gulf study. Do not pool their results.
- The three files ending in `_target.csv` hold measured pressures for scoring. The prediction script reads each after estimating pressures for the corresponding test. The independent preparation check uses the measured pressures only to verify the files.

## Reading the output

| File | Contents |
| --- | --- |
| `gulf.csv` | Estimates for Models 1–4, the local gradient, comparison fits with the same inputs as Model 1, both well lists and the pressure reporting rules |
| `depth.csv` | Gauge positions and estimates in the 678 wells, with the contributions of pressure and height and of density in both orders |
| `north.csv` | Model 1 and local gradient estimates for Norway and Denmark |
| `region.csv` | Model 5 and the local gradient for the Gulf, South Australia, Utah and the Northwest Territories |
| `accuracy.csv` | Mean absolute error in MPa, mean absolute percentage error, R² and the percentage within 10% |

Compare the Gulf results with Tables 7 and 12 and the regional results with Table 8. Positive values in the last five columns of `depth.csv` mean that the absolute pressure error fell. In `gulf.csv`, a one in a selection column marks a selected well. Empty cells in the additional pressure columns identify wells without a measurement in the range. The program reproduces the main fits and point estimates. The workbook also includes follow-up analyses such as uncertainty intervals and alternative testing budgets.

