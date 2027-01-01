# Diesel Warriors: 3-Year Oil Production Forecasting

Our entry for the Energy A.I. Hackathon 2026 at The University of Texas at Austin. It predicts how much oil 12 new wells will produce in their first three years, with 100 uncertainty realizations per well, from the well logs and production history of 71 existing wells.

**Team:** Akhil Kotturi, Jayant Bhaskaruni, Arav Sawhney, Keshav Partha, Aahan Shah

## Results

Error on 15 wells held out from training:

| Model | RMSE (million bbl) | R² |
|---|---:|---:|
| Ridge | 7.95 | 0.757 |
| XGBoost | 5.57 | 0.881 |
| Weighted ensemble (submitted) | 6.74 | 0.825 |

The ensemble weights (41% XGBoost, 59% Ridge) come from 5-fold cross-validation on the training wells, where Ridge had the lower error. XGBoost did better on the holdout, but with only 15 wells that ranking could easily change, so the weights were not tuned to it.

Predictions for the 12 new wells range from 9.4 to 50.2 million barrels. They are in [solution.csv](solution.csv).

## Setup

You need Python 3.12.

```bash
git clone https://github.com/thunder-12345/PGE-Hackathon---Diesel-Warriors.git
cd PGE-Hackathon---Diesel-Warriors
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running it

Open `DieselWarriors.ipynb` in Jupyter or VS Code and run all cells, or run it from the terminal:

```bash
jupyter nbconvert --to notebook --execute DieselWarriors.ipynb --output run.ipynb
```

It takes about two minutes on a laptop CPU and **overwrites `solution.csv`**. Results shift a little between package versions: a rerun with the versions in `requirements.txt` moved the point predictions by up to 4% and gave a holdout R² of 0.822. Individual realizations moved more, by up to 39%.

## Tests

```bash
python -m pytest
```

The tests load the feature functions straight from the notebook and check that:

- the 3-year target covers exactly 36 months, whatever order the rows are in
- a well's own production never leaks into its neighbor features
- `solution.csv` has the 12 required wells, 100 realizations each, and no missing or negative values

## Files

| Path | Contents |
|---|---|
| `DieselWarriors.ipynb` | The full workflow |
| `DieselWarriors.pptx` | Final presentation |
| `solution.csv` | Submitted predictions and realizations |
| `Well_log_data_*.csv` | Well logs: 71 producing wells, 12 new wells |
| `Production_history_production_wells.csv` | Monthly cumulative oil, gas and water |
| `Well_log_data_explanation.pdf` | Meaning of each well log column |
| `2d_sand_proportion.npy` | Seismic sand map (provided, not used by the model) |
| `docs/ARCHITECTURE.md` | How the pipeline works, and its limitations |
| `docs/HACKATHON_BRIEF.md` | The original problem statement from the organizers |

The data and problem statement were provided by the hackathon organizers, credited in the [brief](docs/HACKATHON_BRIEF.md).
