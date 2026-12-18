import numpy as np
import pandas as pd

from exoplanet_detection.catalogs import label_toi, read_vizier, to_btjd
from exoplanet_detection.dataset import assign_splits, find_conflicts, group_neighbours, match_period


def toi(rows):
    frame = pd.DataFrame(rows, columns=["TIC ID", "TFOPWG Disposition", "Comments"])
    fixed = {"Period (days)": 3.0, "Epoch (BJD)": 2458326.5, "TESS Mag": 10.0, "RA": "01:30:00", "Dec": "-00:30:00"}
    return frame.assign(**fixed)


def test_times_use_the_tess_zero_point():
    assert to_btjd(2458326.5, "BJD") == 1326.5
    assert to_btjd(100.0, "BKJD") == 100.0 - 2167.0
    assert to_btjd(1500.0, "BTJD") == 1500.0


def test_toi_labels():
    got = label_toi(toi([
        (1, "CP", ""), (2, "PC", "likely NEB"), (3, "FP", "retired as TFOP FP/NEB"), (4, "FP", "V-shaped"),
        (5, "FP", "possible NEB"), (6, "FP", "retired as TFOP FP/EB"), (7, "FA", ""), (8, "FP", "TFOP FP/SB1"),
        (9, "FP", "probably NEB; V-shaped"),
    ])).set_index("tic")
    assert got["label"].to_dict() == {1: "planet", 2: "candidate", 3: "blend", 4: "unused", 5: "unused",
                                      6: "eb", 7: "other", 8: "eb", 9: "unused"}
    assert got.loc[1, "epoch"] == 1326.5
    assert got.loc[1, "ra"] == 22.5 and got.loc[1, "dec"] == -0.5


def test_conflicting_labels_are_found():
    rows = pd.DataFrame({"tic": [1, 1, 2, 2, 3], "label": ["planet", "eb", "planet", "planet", "eb"], "source": "x"})
    assert find_conflicts(rows) == {1}


def test_neighbours_with_one_signal_share_a_group():
    rows = pd.DataFrame({"tic": [1, 2, 3, 4], "ra": [10.0, 10.02, 10.02, 50.0], "dec": 0.0,
                         "period": [3.0, 6.0001, 4.4, 3.0]})
    group = group_neighbours(rows)
    assert group[0] == group[1]
    assert len({group[0], group[2], group[3]}) == 3


def test_no_star_or_group_is_in_two_splits():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"tic": rng.integers(0, 300, 900), "label": rng.choice(["planet", "eb"], 900)})
    rows["group"] = rows["tic"] // 2
    rows["split"] = assign_splits(rows, rng)
    assert rows["split"].notna().all()
    assert rows.groupby("group")["split"].nunique().max() == 1
    assert rows.groupby("tic")["split"].nunique().max() == 1
    assert set(rows["split"]) == {"train", "validation", "test"}


def test_period_matching():
    assert match_period(3.001, 3.0) == "exact"
    assert match_period(1.5, 3.0) == "alias"
    assert match_period(2.2, 3.0) == "no"


def test_vizier_tables(tmp_path):
    path = tmp_path / "x.tsv"
    path.write_text("#Table\tA_t1:\n#Name: x\nTIC\tPer\n \td\n---\t---\n001\t 2.5\n002\t   \n\n#Table\tA_t2:\n\nTIC\tP\n \td\n---\t---\n7\t1\n")
    got = read_vizier(path)
    assert list(got) == ["A_t1", "A_t2"]
    assert got["A_t1"]["Per"].iloc[0] == "2.5"
