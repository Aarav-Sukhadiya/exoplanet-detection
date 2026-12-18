import numpy as np
import pandas as pd

from exoplanet_detection.catalogs import label_toi, read_vizier, to_btjd
from exoplanet_detection.data import aws_link
from exoplanet_detection.dataset import MIX, assign_splits, find_conflicts, group_neighbours, match_period, pick_stars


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
        (5, "FP", "possible NEB"), (6, "FP", "retired as TFOP FP/EB"), (7, "FA", "momentum dump; TFOP FA"), (8, "FP", "TFOP FP/SB1"),
        (9, "FP", "probably NEB; V-shaped"), (10, "FA", "TFOP FA/Phantom"),
        (11, "FA", "low SNR; same signal as TOI 4022"), (12, "FA", ""),
    ])).set_index("tic")
    assert got["label"].to_dict() == {1: "planet", 2: "candidate", 3: "blend", 4: "unused", 5: "unused",
                                      6: "eb", 7: "other", 8: "eb", 9: "unused",
                                      10: "unused", 11: "unused", 12: "unused"}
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


def test_splits_are_whole_groups_and_never_change_when_data_grows():
    group = pd.Series(np.repeat(np.arange(1000, 3000), 2))
    split = pd.Series(assign_splits(group))
    assert split.groupby(group).nunique().max() == 1
    assert abs((split == "train").mean() - 0.7) < 0.04
    some = group.sample(500, random_state=0)
    assert (assign_splits(some) == split[some.index]).all()


def test_bigger_datasets_keep_the_same_stars():
    rng = np.random.default_rng(0)
    kinds = [(label, kind) for label in MIX for kind in MIX[label]]
    pick = rng.integers(0, len(kinds), 8000)
    rows = pd.DataFrame({"tic": np.arange(8000), "label": [kinds[i][0] for i in pick],
                         "kind": [kinds[i][1] for i in pick], "tmag": rng.uniform(7, 14, 8000)})
    assert pick_stars(rows, 100) <= pick_stars(rows, 300)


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


def test_aws_link():
    name = "tess2019331140908-s0019-0000000470381900-0164-s_lc.fits"
    assert aws_link(name) == f"https://stpubdata.s3.amazonaws.com/tess/public/tid/s0019/0000/0004/7038/1900/{name}"
