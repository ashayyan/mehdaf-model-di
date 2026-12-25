"""More different pictures from the same ones: other shirts, shadows on the grass, and people who hide each other."""
import cv2
import numpy as np

UNLIKE = 26                    # a pixel that is so far from the ground (sum over the colours) belongs to the person
BALL = 8                       # pixels around the ball that stay as they are
MIXED = 45                     # the strips beside a box vary by more than this: somebody stands there, or it is no plain ground


def _shape(img, box):
    """The part of the picture (rows, columns) in the box, and which of its pixels are the person's; None if not clear."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(box[0]), int(box[1]), int(np.ceil(box[2])), int(np.ceil(box[3]))
    if x0 < 3 or y0 < 3 or x1 > w - 3 or y1 > h - 3 or x1 - x0 < 4 or y1 - y0 < 9:
        return None
    beside = np.concatenate([img[y0:y1, x0 - 3:x0], img[y0:y1, x1:x1 + 3]]).reshape(-1, 3).astype(np.int16)
    ground = np.median(beside, 0)
    if np.abs(beside - ground).sum(1).mean() > MIXED:
        return None
    person = (np.abs(img[y0:y1, x0:x1] - ground).sum(2) > UNLIKE).astype(np.uint8)
    person = cv2.morphologyEx(person, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    return ((slice(y0, y1), slice(x0, x1)), person) if 0.25 < person.mean() < 0.9 else None


def kits(img, boxes, rng):
    """Change the clothes, the same way for all whose shirts have about the same colour. Heads stay as they are."""
    turn, colourful, light = rng.integers(0, 180, 6), rng.uniform(0.5, 1.6, 6), rng.uniform(0.6, 1.35, 6)
    for box in boxes:
        found = _shape(img, box)
        if found is None:
            continue
        part, person = found
        hsv = cv2.cvtColor(img[part], cv2.COLOR_BGR2HSV).astype(np.int16)
        chest = slice(len(person) // 6, len(person) // 2)
        k = int(np.median(hsv[chest][person[chest]][:, 0])) // 30 if person[chest].any() else 0
        hsv[..., 0] = (hsv[..., 0] + turn[k]) % 180
        hsv[..., 1:] = (hsv[..., 1:] * (colourful[k], light[k])).clip(0, 255)
        person[:len(person) // 7] = False
        img[part][person] = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)[person]


def shadow(img, rng):
    """The picture, darker on one side of a line, as when the roof of a stand hides the sun."""
    h, w = img.shape[:2]
    way, at = rng.uniform(0, 2 * np.pi), rng.uniform(0.2, 0.8, 2) * (w, h)
    side = (np.arange(w) - at[0]) * np.cos(way) + (np.arange(h)[:, None] - at[1]) * np.sin(way)
    dark = np.clip(side / rng.uniform(1, 12) + 0.5, 0, 1) * (1 - rng.uniform(0.45, 0.8))
    return (img * (1 - dark)[..., None]).astype(np.uint8)


def beside(img, boxes, care, rng, most=4, ball=None):
    """Copy people of the picture to where they stand half in front of others or half behind them.

    care: 0 where nobody can say who stands there; no one is copied to such a place. ball: its place or None; it
    must neither be copied nor hidden. Returns all boxes, the old ones first.
    """
    h, w = img.shape[:2]
    boxes, high = list(boxes), np.array([max(b[3] - b[1], 1) for b in boxes])

    def at_ball(x0, y0, x1, y1):
        return ball is not None and x0 - BALL < ball[0] < x1 + BALL and y0 - BALL < ball[1] < y1 + BALL

    for _ in range(rng.integers(1, most + 1) if boxes else 0):
        i = rng.integers(len(high))
        j = rng.choice(np.flatnonzero((high > 0.8 * high[i]) & (high < 1.25 * high[i])))
        there, new = _shape(img, boxes[i]), _shape(img, boxes[j])
        if there is None or new is None or at_ball(*boxes[j]):
            continue
        looks, person = img[new[0]].copy(), new[1]
        if rng.random() < 0.5 or i == j:
            looks, person = looks[:, ::-1], person[:, ::-1]
        tall, wide = person.shape
        x = int(boxes[i][0] + rng.choice([-1, 1]) * rng.uniform(0.25, 0.95) * (boxes[i][2] - boxes[i][0]))
        y = int(boxes[i][3] - tall + rng.uniform(-0.3, 0.3) * high[i])
        if x < 0 or y < 0 or x + wide > w or y + tall > h or not care[y + tall // 2, x + wide // 2] \
                or at_ball(x, y, x + wide, y + tall):
            continue
        to = slice(y, y + tall), slice(x, x + wide)
        if y + tall < boxes[i][3]:                                      # he stands farther away: the other one hides him
            hidden = np.zeros((h, w), bool)
            hidden[there[0]] = there[1]
            person = person & ~hidden[to]
            if person.mean() < 0.12:
                continue
        img[to][person] = looks[person]
        boxes.append(np.array([x, y, x + wide, y + tall], float))
    return np.array(boxes).reshape(-1, 4)
