"""Paint original kits (random colours, patterns, shirt numbers) for the simulator."""
import os
import shutil

import cv2
import numpy as np

PALETTE = {  # BGR
    "red": (40, 30, 200), "blue": (190, 70, 20), "white": (235, 235, 235), "black": (30, 30, 30),
    "yellow": (30, 210, 240), "sky": (230, 180, 100), "green": (60, 130, 20), "orange": (20, 120, 240),
    "purple": (140, 40, 100), "claret": (60, 20, 110), "navy": (90, 40, 20), "pink": (170, 120, 240),
}


def _lab(bgr):
    return cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)


def pick_colours(rng, n=5, min_dist=60):
    """Pick n colours that are far apart: home, away, home GK, away GK, referee."""
    names = list(PALETTE)
    while True:
        c = list(rng.choice(names, n, replace=False))
        labs = [_lab(PALETTE[x]) for x in c]
        if np.linalg.norm(labs[0] - labs[1]) > min_dist and all(
                np.linalg.norm(labs[i] - labs[j]) > min_dist * 0.7 for i in (0, 1) for j in range(2, n)):
            return c


def paint(template, main, shorts, number, pattern, accent):
    im = np.zeros_like(template)
    im[..., 3] = 255
    def rect(x0, y0, x1, y1, col):
        cv2.rectangle(im, (x0, y0), (x1, y1), (*col, 255), -1)
    rect(0, 0, 1023, 419, main)                       # shirt, front and back
    if pattern == "stripes":
        for x in range(0, 1024, 110):
            rect(x, 0, x + 45, 419, accent)
    elif pattern == "hoops":
        for y in range(40, 420, 110):
            rect(0, y, 1023, y + 45, accent)
    elif pattern == "sleeves":
        for x0, x1 in ((0, 125), (385, 640), (900, 1023)):
            rect(x0, 0, x1, 165, accent)
    rect(0, 420, 1023, 582, shorts)                   # shorts
    rect(0, 583, 1023, 1023, main)                    # socks
    dark = sum(main) > 380
    ink = (20, 20, 20) if dark else (245, 245, 245)
    for cx, cy, scale in ((768, 230, 6.0), (330, 120, 2.0)):   # back, then chest
        txt = str(number)
        (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, scale, int(scale * 4))
        cv2.putText(im, txt, (cx - w // 2, cy + h // 2), cv2.FONT_HERSHEY_DUPLEX, scale, (*ink, 255), int(scale * 4),
                    cv2.LINE_AA)
    return im


def _edit(path, *pairs):
    """Rewrite a symlinked text file as a private copy with replacements."""
    with open(path) as f:
        text = f.read()
    for old, new in pairs:
        if old not in text:
            raise ValueError(f"{old!r} not found in {path}")
        text = text.replace(old, new)
    os.unlink(path)
    with open(path, "w") as f:
        f.write(text)


def make_data_dir(src, dst, rng):
    """Symlinked copy of the engine data with freshly painted kits. Returns the kit description."""
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=os.symlink)
    tex = os.path.join(dst, "media/objects/players/textures")
    template = cv2.imread(os.path.join(tex, "kit_template.bmp"), cv2.IMREAD_UNCHANGED)
    cols = pick_colours(rng)
    kits = {"names": cols, "bgr": [PALETTE[c] for c in cols], "numbers": []}
    for team in (0, 1):
        numbers = [1] + sorted(int(x) for x in rng.choice(np.arange(2, 40), 10, replace=False))
        kits["numbers"].append(numbers)
        pattern = str(rng.choice(["plain", "plain", "stripes", "hoops", "sleeves"]))
        accent = tuple(int(v) for v in np.clip(np.array(PALETTE[cols[team]]) * 0.55 + 30, 0, 255))
        shorts = PALETTE[cols[team]] if rng.random() < 0.6 else ((235, 235, 235) if rng.random() < 0.5 else (30, 30, 30))
        for i in range(11):
            keeper = i == 0
            main = PALETTE[cols[2 + team]] if keeper else PALETTE[cols[team]]
            im = paint(template, main, main if keeper else shorts, numbers[i], "plain" if keeper else pattern, accent)
            cv2.imwrite(os.path.join(tex, f"kit_t{team}_p{i}.bmp"), im)
    ambient, exposure = float(rng.uniform(0.5, 1.4)), float(rng.uniform(1.4, 2.6))
    _edit(os.path.join(dst, "media/shaders/ambient.frag"),
          ("float brightness = 0.15f;", f"float brightness = {ambient:.3f}f;"),
          ("for (int i = 0; i < SSAO_kernelSize; ++i)", "for (int i = 0; i < 0; ++i)"))
    _edit(os.path.join(dst, "media/shaders/postprocess.frag"), ("int SSAO_blurSize = 4;", "int SSAO_blurSize = 1;"),
          ("float brightness = 1.0f;", f"float brightness = {exposure:.3f}f;"))
    kits["ambient"], kits["exposure"] = ambient, exposure
    ref = os.path.join(tex, "referee_kit.bmp")
    os.unlink(ref)
    cv2.imwrite(ref, paint(template, PALETTE[cols[4]], (30, 30, 30), "", "plain", (30, 30, 30)))
    return kits
