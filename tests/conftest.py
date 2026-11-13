import shutil
from pathlib import Path

import pytest

from protein_mlops import dataset

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("built")
    dataset.build(RAW, out)
    return out


@pytest.fixture
def run_dir(tmp_path):
    yield tmp_path / "run"
    shutil.rmtree(tmp_path, ignore_errors=True)
