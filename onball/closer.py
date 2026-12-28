"""A closer look at each person: is it a player, a keeper, a referee or somebody from beside the pitch?

The finder reads small pictures, in which a referee is a dozen dark pixels. Here everybody is cut out as sharp as the video
shows them, every now and then, and a small network tells from flag, socks and trousers who that is. onball/people.py puts
that together with what the finder sees, clothes and places.
"""
import cv2
import numpy as np

from .schema import FRAME_H, FRAME_W

LOOK_EVERY = 6                 # one image in so many: about two looks a second
CROP = 96, 64                  # height and width of the picture of one person
ROOM = 1.4                     # it is so many times as high as the box
LEAST = 12                     # and at least so many pixels of the video
SHARPEST = 3                   # times the size of the usual picture; it has learned from videos of 1920 x 1080
AT_ONCE = 32                   # people, on the processor: more are slower


def size_for(width, height):
    """(width, height) of the pictures to cut people from, for a video of this size: in the shape of the finder's pictures."""
    times = min(max(width / FRAME_W, height / FRAME_H, 1), SHARPEST)
    return round(FRAME_W * times), round(FRAME_H * times)


def cut(image, box):
    """The person in the box (pixels of the usual picture) out of an image of any size in its shape."""
    times = image.shape[1] / FRAME_W
    x, y = (box[0] + box[2]) / 2 * times, (box[1] + box[3]) / 2 * times
    zoom = CROP[0] / max((box[3] - box[1]) * times * ROOM, LEAST)
    where = np.array([[zoom, 0, CROP[1] / 2 - x * zoom], [0, zoom, CROP[0] / 2 - y * zoom]], np.float32)
    return cv2.warpAffine(image, where, CROP[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class CloserLook:
    """net: the loaded closer.onnx."""

    def __init__(self, net):
        self.net = net

    def __call__(self, image, boxes):
        """How likely each one is what schema.KINDS names (K, 4). image is RGB, boxes (K, 4 or more) are in the usual picture."""
        out = [np.zeros((0, 4), np.float32)]
        for i in range(0, len(boxes), AT_ONCE):
            crops = np.stack([cut(image, b) for b in boxes[i:i + AT_ONCE]])
            x = crops[..., ::-1].transpose(0, 3, 1, 2).astype(np.float32) / 255        # blue first, as it has learned
            said = self.net({"person": x})[0]
            said = np.exp(said - said.max(1, keepdims=True))
            out.append(said / said.sum(1, keepdims=True))
        return np.concatenate(out)
