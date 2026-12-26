import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from onball.nets import Locator  # noqa: E402
from training import box_sizes  # noqa: E402


def softly(x):
    return box_sizes.UNIT * np.logaddexp(0, x)


def test_the_last_layer_learns_the_real_sizes():
    """Sizes that a careful network pulled to the middle come out right, whatever is before the last layer."""
    torch.manual_seed(0)
    net, rng = Locator().eval(), np.random.default_rng(0)
    real = np.exp(rng.uniform(np.log(10), np.log(60), (500, 2)))
    was = (np.log(np.expm1(real / box_sizes.UNIT)) + 0.5) / 1.3
    found = softly(was) * np.exp(rng.normal(0, 0.05, was.shape))
    found[:25] *= 2                                                            # some pairs are not the same person
    state = net.state_dict()
    new = box_sizes.correct(state, np.stack([found, real], 2))
    image = torch.rand(1, 3, 96, 96)
    with torch.no_grad():
        before = net.raw(image)
        net.load_state_dict(new)
        after = net.raw(image)
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
    assert torch.equal(before[2][:, :2], after[2][:, :2])
    out = np.log(np.expm1(before[2][:, 2:].double().numpy() / box_sizes.UNIT))
    assert after[2][:, 2:].numpy() == pytest.approx(softly(out * 1.3 - 0.5), rel=0.1)


def test_a_finder_of_larger_pictures_learns_sizes_in_its_own_pixels():
    """The boxes that are compared are in the usual pixels, the last layer works in those of the network."""
    torch.manual_seed(0)
    real = np.random.default_rng(0).uniform((8, 16), (30, 60), (400, 2))
    sizes = np.stack([real * 0.6 + 6, real], 2)
    big = Locator(frame=(960, 540)).state_dict()
    layer = box_sizes.correct(big, sizes)
    was = np.log(np.expm1(sizes[:, :, 0] * 1.5 / box_sizes.UNIT))            # what the last layer says for these people
    for row, k in ((3, 0), (4, 1)):
        times = (layer["player.1.weight"][row] / big["player.1.weight"][row]).mean().item()
        add = layer["player.1.bias"][row].item() - big["player.1.bias"][row].item() * times
        assert softly(was[:, k] * times + add) / 1.5 == pytest.approx(sizes[:, k, 1], rel=0.05)


def test_people_are_paired_with_their_own_boxes(tmp_path):
    """Those at the border are left out, and those without a partner too."""
    boxes = np.float32([[100, 100, 120, 150], [200, 100, 220, 150], [0, 100, 15, 150], [np.nan] * 4])
    jpeg = cv2.imencode(".jpg", np.zeros((360, 640, 3), np.uint8))[1].tobytes()
    (tmp_path / "1200.loc").write_bytes(jpeg)
    np.savez(tmp_path / "1200.npz", loc_ends=[len(jpeg)], loc_at=[0], loc_boxes=boxes[None], xy=np.zeros((1, 2)), seen=[False],
             loc_known=np.array([False, True]), loc_care=np.ones((1, 45, 80), bool))

    def net(image):
        heat, box = torch.zeros(1, 1, 45, 80), torch.zeros(1, 4, 45, 80)
        for x in (110, 7, 400):
            heat[0, 0, 15, x // 8] = 0.9
            box[0, :, 15, x // 8] = torch.tensor([x / 8 - x // 8, 125 / 8 - 15, 16.0, 40.0])
        return torch.zeros(1, 1, 90, 160), heat, box
    net.size = 640, 360
    got = box_sizes.pairs(net, box_sizes.Pictures(tmp_path, False), [1200])
    assert got.tolist() == [[[16, 20], [40, 50]]]


def test_a_finder_gets_pictures_of_the_size_that_it_reads(tmp_path):
    jpeg = cv2.imencode(".jpg", np.zeros((360, 640, 3), np.uint8))[1].tobytes()
    (tmp_path / "1200.loc").write_bytes(jpeg)
    np.savez(tmp_path / "1200.npz", loc_ends=[len(jpeg)], loc_at=[0], loc_boxes=np.float32([[[100, 100, 120, 150]]]), xy=np.zeros((1, 2)),
             seen=[False], loc_known=np.array([False, True]), loc_care=np.ones((1, 45, 80), bool))

    def net(image):
        assert image.shape == (1, 3, 540, 960)
        heat, box = torch.zeros(1, 1, 68, 120), torch.zeros(1, 4, 68, 120)
        heat[0, 0, 23, 20], box[0, :, 23, 20] = 0.9, torch.tensor([165 / 8 - 20, 187.5 / 8 - 23, 24.0, 60.0])
        return torch.zeros(1, 1, 135, 240), heat, box
    net.size = 960, 540
    assert box_sizes.pairs(net, box_sizes.Pictures(tmp_path, False), [1200]).tolist() == [[[16, 20], [40, 50]]]
