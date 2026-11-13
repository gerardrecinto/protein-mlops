import numpy as np

from protein_mlops import dataset
from protein_mlops.mmcif import parse_structure
from tests.conftest import RAW

CRAMBIN = "TTCCPSIVARSNFNVCRLPGTPEAICATYTGCIIIPGATCPGDYAN"


def test_parse_crambin():
    chains = parse_structure(RAW / "1CRN.cif")
    assert len(chains) == 1
    c = chains[0]
    assert c["seq"] == CRAMBIN
    assert c["ca"].shape == (46, 3)


def test_waters_and_ligands_are_skipped():
    for f in RAW.glob("*.cif"):
        for c in parse_structure(f):
            assert len(c["seq"]) == len(c["ca"])
            assert set(c["seq"]) <= set("ACDEFGHIKLMNPQRSTVWY")


def test_dataset_is_consistent(built):
    meta = dataset.load(built)
    coords = np.load(built / "coords.npz")
    for r in meta["records"]:
        assert coords[r["id"]].shape == (len(r["seq"]), 3)
    assert {r["split"] for r in meta["records"]} == {"train", "val"}


def test_no_entry_in_both_splits(built):
    meta = dataset.load(built)
    train = {r["entry"] for r in meta["records"] if r["split"] == "train"}
    val = {r["entry"] for r in meta["records"] if r["split"] == "val"}
    assert train and val and not (train & val)


def test_version_is_stable(built, tmp_path):
    again = dataset.build(RAW, tmp_path)
    assert again["version"] == dataset.load(built)["version"]
