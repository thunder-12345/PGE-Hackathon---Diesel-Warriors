"""Tests for the notebook's feature functions and the submitted solution.csv."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent.parent
OIL = "Cumulative Oil Production, BBL"


def notebook_functions():
    """Defines the notebook's functions without running its (slow) training cells."""
    cells = json.loads((ROOT / "DieselWarriors.ipynb").read_text())["cells"]
    namespace = {"np": np, "pd": pd, "cdist": cdist}
    for cell in cells:
        if cell["cell_type"] == "code":
            tree = ast.parse("".join(cell["source"]))
            tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
            exec(compile(tree, "DieselWarriors.ipynb", "exec"), namespace)
    return namespace


notebook = notebook_functions()


def history(well_id, months, monthly=10.0, start=0.0):
    return pd.DataFrame({"Well_ID": well_id, "Date": pd.date_range("2019-01-01", periods=months, freq="MS"),
                         OIL: start + monthly * np.arange(months)})


def test_target_is_36_months_of_production_after_the_first_record():
    result = notebook["get_3yr_cumulative_oil"](history(1, months=60, start=500))
    assert result["CumOil_3yr"].tolist() == [360.0]


def test_target_does_not_depend_on_row_order():
    shuffled = pd.concat([history(1, 60), history(2, 60, monthly=20)]).sample(frac=1, random_state=0)
    result = notebook["get_3yr_cumulative_oil"](shuffled).set_index("Well_ID")["CumOil_3yr"]
    assert result.to_dict() == {1: 360.0, 2: 720.0}


def test_every_real_well_has_a_full_three_years():
    records = pd.read_csv(ROOT / "Production_history_production_wells.csv").groupby("Well_ID").size()
    assert len(records) == 71
    assert records.min() >= 37


def test_logs_become_one_row_per_well():
    logs = pd.DataFrame({"Well_ID": [1, 1, 2, 2], "X": [5, 5, 9, 9], "Y": [6, 6, 8, 8], "phi": [0.1, 0.3, 0.2, np.nan]})
    result = notebook["aggregate_well_logs"](logs).set_index("Well_ID")
    assert result.loc[1, "phi_mean"] == pytest.approx(0.2)
    assert result.loc[1, ["phi_min", "phi_max", "X", "Y"]].tolist() == [0.1, 0.3, 5, 6]
    assert result.loc[2, "phi_mean"] == pytest.approx(0.2)  # missing readings are skipped


@pytest.fixture
def wells():
    return pd.DataFrame({"Well_ID": [1, 2, 3], "X": [0.0, 3.0, 100.0], "Y": [0.0, 4.0, 0.0],
                         "CumOil_3yr": [1000.0, 10.0, 10.0]})


def test_a_well_never_sees_its_own_production(wells):
    before = notebook["add_nn_features"](wells, wells, ks=(1, 2)).iloc[0]
    changed = wells.assign(CumOil_3yr=[9e9, 10.0, 10.0])
    after = notebook["add_nn_features"](changed, changed, ks=(1, 2)).iloc[0]
    assert before["dist_nn1"] == pytest.approx(5.0)
    assert before["nn_idw_k1"] == after["nn_idw_k1"] == pytest.approx(10.0)
    assert before["nn_idw_k2"] == after["nn_idw_k2"]


def test_closer_neighbors_count_more(wells):
    new_well = pd.DataFrame({"Well_ID": [99], "X": [1.0], "Y": [0.0]})
    result = notebook["add_nn_features"](new_well, wells, ks=(3,)).iloc[0]
    assert result["nn_idw_k3"] > wells["CumOil_3yr"].mean()


@pytest.fixture(scope="module")
def solution():
    return pd.read_csv(ROOT / "solution.csv")


def test_solution_has_the_required_layout(solution):
    assert solution.columns.tolist() == ["Well_ID", "Prediction_BBL"] + [f"R{i}" for i in range(1, 101)]
    assert solution["Well_ID"].tolist() == list(range(72, 84))


def test_solution_values_are_usable(solution):
    values = solution.drop(columns="Well_ID")
    assert np.isfinite(values).all(axis=None)
    assert (values > 0).all(axis=None)
    assert (values.filter(regex=r"^R\d").nunique(axis=1) > 50).all()  # realizations really vary
