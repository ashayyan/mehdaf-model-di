import numpy as np
import pytest

torch = pytest.importorskip("torch")
from onball.closer import CROP, CloserLook  # noqa: E402
from onball.nets import Closer  # noqa: E402
from onball.onnx_export import export  # noqa: E402
from onball.runtime import load  # noqa: E402
from training.train_closer import main  # noqa: E402

torch.set_num_threads(2)
SHIRT = {"A": (40, 40, 200), "B": (200, 60, 40), "a": (60, 200, 220), "b": (200, 40, 200), "R": (20, 20, 20), "O": (240, 240, 240)}


def crops(folder, name, n, seed):
    """People as plain figures on grass: BGR, as cut() of a BGR image gives them."""
    rng = np.random.default_rng(seed)
    letters = rng.choice(list(SHIRT) + ["?"], n)
    x = np.empty((n, *CROP, 3), np.uint8)
    for image, c in zip(x, letters):
        image[:] = (50, 120, 60)
        image[14:82, 20:44] = SHIRT.get(c, (128, 128, 128))
    np.savez(folder / f"{name}.npz", crops=x, letters=letters)


def test_the_network_gives_four_numbers_for_each_person_in_onnx_too(tmp_path):
    net = Closer().eval()
    x = torch.rand(5, 3, *CROP)
    export(net, tmp_path / "closer.onnx")
    said = load(tmp_path / "closer.onnx", "cpu")({"person": x.numpy()})[0]
    assert said.shape == (5, 4)
    np.testing.assert_allclose(said, net(x).detach().numpy(), atol=1e-4)
    assert (tmp_path / "closer.onnx").stat().st_size < 1.2e6


def test_it_learns_who_is_who_and_is_checked_on_other_clips(tmp_path, capsys):
    data, out = tmp_path / "data", tmp_path / "new" / "out"
    data.mkdir()                                                      # out is made by the training
    for k in range(3):
        crops(data, f"clip{k}", 160, k)
    crops(data, "held", 60, 9)
    main([str(data), str(out), "--held", "held", "--epochs", "12", "--batch", "32"])
    said = capsys.readouterr().out
    assert "3 clips, 1 held out" in said and "referee" in said
    look = CloserLook(load(out / "closer.onnx", "cpu"))
    image = np.full((360, 640, 3), (60, 120, 50), np.uint8)
    image[100:140, 200:214], image[100:140, 300:314] = SHIRT["R"], SHIRT["O"]
    chances = look(image, np.array([(200, 100, 214, 140), (300, 100, 314, 140)]))
    assert chances.argmax(1).tolist() == [2, 3], chances.round(2)
    assert (out / "closer.pt").is_file()
