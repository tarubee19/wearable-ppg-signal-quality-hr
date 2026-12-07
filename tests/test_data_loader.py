import numpy as np
import pytest

from src.data.integrity import check_device
from src.data.multisite_loader import list_participants, load_all, load_device
from src.data.synthetic import write_multisite_like


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    r = tmp_path_factory.mktemp("ms")
    write_multisite_like(r, participants=("P1", "P2", "P10"), devices=("Earring", "Ring"), minutes=1.5)
    return r


def test_refuses_synthetic_by_default(root):
    with pytest.raises(RuntimeError):
        load_device(root, "P1", "Earring")


def test_participant_sorting_numeric(root):
    assert list_participants(root) == ["P1", "P2", "P10"]


def test_load_shapes_and_integrity(root):
    ds = load_all(root, "Earring", allow_synthetic=True)
    assert len(ds) == 3
    for d in ds:
        assert d.arrays["ppg_green"].shape[1] == 800 and d.fs == 100.0
        failed = [r for r in check_device(d) if not r["passed"]]
        assert failed == [], failed


def test_exclusions_are_logged(root, tmp_path):
    import shutil
    src = root / "P1" / "alignment_windows_P1_Earring.npz"
    z = dict(np.load(src))
    z["hr_gt"] = z["hr_gt"].copy(); z["hr_gt"][:4] = np.nan
    z["ppg_green"] = z["ppg_green"].copy(); z["ppg_green"][5, 3] = np.inf
    (tmp_path / "P1").mkdir()
    np.savez(tmp_path / "P1" / "alignment_windows_P1_Earring.npz", **z)
    d = load_device(tmp_path, "P1", "Earring", allow_synthetic=True)
    reasons = dict(d.exclusions)
    assert reasons["hr_gt_invalid_or_out_of_range"] == 4 and reasons["nonfinite_signal"] == 1
    assert d.n == len(z["hr_gt"]) - 5


def test_missing_required_key_raises(tmp_path):
    (tmp_path / "P1").mkdir()
    np.savez(tmp_path / "P1" / "alignment_windows_P1_Earring.npz", hr_gt=np.ones(3))
    with pytest.raises(KeyError):
        load_device(tmp_path, "P1", "Earring")


