import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")
import torch  # noqa: E402

from onball import pitch  # noqa: E402
from onball.nets import Encoder, Locator, PitchFinder  # noqa: E402
from training.train_temporal import as_seen, networks, work_folder  # noqa: E402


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


def test_stored_vectors_belong_to_the_way_the_pitch_is_followed(tmp_path, monkeypatch):
    """The ball path uses it."""
    (tmp_path / "a.pt").write_bytes(b"one"), (tmp_path / "pitch.py").write_text("other code")
    first = work_folder(tmp_path, tmp_path / "a.pt")
    monkeypatch.setattr(pitch, "__file__", str(tmp_path / "pitch.py"))
    assert work_folder(tmp_path, tmp_path / "a.pt") != first


@pytest.mark.parametrize("kind", [Locator, PitchFinder])
def test_training_starts_from_a_finder_with_or_without_the_pitch(tmp_path, kind):
    torch.save(kind().state_dict(), tmp_path / "loc.pt")
    torch.save({"net": Encoder().state_dict()}, tmp_path / "enc.pt")
    locator, encoder = networks(tmp_path / "loc.pt", tmp_path / "enc.pt")
    assert type(locator) is kind and not encoder.training
