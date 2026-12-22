"""Make simulated pictures vary the way real broadcasts do."""
import cv2
import numpy as np


class Look:
    """One random camera look, applied the same way to every image of a clip."""

    def __init__(self, rng, strength=1.0):
        s = strength
        gain = rng.uniform(1 - 0.3 * s, 1 + 0.3 * s) * rng.uniform(1 - 0.15 * s, 1 + 0.15 * s, 3)
        ramp = np.arange(256)[:, None] / 255.0
        curve = np.clip(ramp ** np.exp(rng.uniform(-0.45, 0.45) * s) * gain + rng.uniform(-0.1, 0.1) * s, 0, 1)
        self.lut = (curve * 255).astype(np.uint8).reshape(256, 1, 3)
        self.hue, self.sat = int(rng.integers(-10, 11) * s), rng.uniform(1 - 0.5 * s, 1 + 0.4 * s)
        self.blur = rng.uniform(0.4, 1.3) if rng.random() < 0.4 * s else 0
        self.quality = int(rng.integers(25, 80)) if rng.random() < 0.4 * s else 0
        self.noise = rng.uniform(2, 14) if rng.random() < 0.4 * s else 0
        self.sharpen = rng.uniform(0.5, 2.0) if not self.blur and rng.random() < 0.5 * s else 0

    def colour(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(np.int16) + self.hue) % 180
        hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=self.sat)
        return cv2.LUT(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), self.lut)

    def grain(self, img, rng):
        if self.blur:
            img = cv2.GaussianBlur(img, (0, 0), self.blur)
        if self.noise:
            img = np.clip(img + rng.standard_normal(img.shape, np.float32) * self.noise, 0, 255).astype(np.uint8)
        if self.sharpen:
            img = cv2.addWeighted(img, 1 + self.sharpen, cv2.GaussianBlur(img, (0, 0), 1.0), -self.sharpen, 0)
        if self.quality:
            img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1], 1)
        return img

    def __call__(self, img, rng):
        return self.grain(self.colour(img), rng)


def zoom_flip(img, rng, low=0.7, high=2.8):
    """Random zoom, shift and mirror. Returns the picture and the 2x3 matrix that moved it."""
    h, w = img.shape[:2]
    s = float(np.exp(rng.uniform(np.log(low), np.log(high))))
    tx, ty = rng.uniform(min(0, w - w * s), max(0, w - w * s)), rng.uniform(min(0, h - h * s), max(0, h - h * s))
    m = np.array([[s, 0, tx], [0, s, ty]])
    if rng.random() < 0.5:
        m[0] = [-s, 0, w - 1 - tx]
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR), m
