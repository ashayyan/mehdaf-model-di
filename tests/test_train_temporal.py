import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")
from training.train_temporal import as_seen, work_folder  # noqa: E402


@pytest.mark.parametrize("read", [7, 10, 12])
def test_what_the_engine_saw_is_paired_with_the_true_answers(read):
    answers = {"action": np.arange(10), "offset": np.arange(10) / 10}
    s = as_seen(np.ones((read, 6), np.float16), np.tile([64.0, 36.0, 0.5, 1.0], (read, 1)), answers)
    n = min(read, 10)
    assert s["x"].shape == (n, 10) and s["use"].all() and len(s["use"]) == n
    assert list(s["targets"]["action"]) == list(range(n)) and len(s["targets"]["offset"]) == n
    np.testing.assert_allclose(s["x"][0, 6:], [0.1, 0.1, 0.5, 1], atol=1e-6)


def test_stored_vectors_belong_to_the_networks_that_made_them(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"one"), (tmp_path / "b.pt").write_bytes(b"two")
    first = work_folder(tmp_path, tmp_path / "a.pt", tmp_path / "b.pt")
    assert first.is_dir() and work_folder(tmp_path, tmp_path / "a.pt", tmp_path / "b.pt") == first
    (tmp_path / "b.pt").write_bytes(b"new")
    assert work_folder(tmp_path, tmp_path / "a.pt", tmp_path / "b.pt") != first
