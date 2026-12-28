"""The networks. Only training needs this file; the finished product runs their ONNX exports."""
import timm
import torch
import torch.nn.functional as F
from torch import nn

from .closer import CROP as PERSON
from .pitch import EVERY, POINTS
from .schema import ACTIONS, FRAME_H, FRAME_W, KINDS, LENGTHS, RESTARTS

SMALL, BIG = "mobilenetv3_small_100", "mobilenetv3_large_100"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


USUAL = FRAME_W, FRAME_H


class _Normalise(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def _backbone(weights, body=SMALL):
    net = timm.create_model(body, features_only=True)
    if weights:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        missing = net.load_state_dict(state, strict=False).missing_keys
        if missing:
            raise ValueError(f"backbone weights do not fit: {missing[:3]}")
    return net


def _sep(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(),
                         nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())


class Locator(nn.Module):
    """Ball heat map at 1/4 size; player centre map and boxes at 1/8 size.

    frame: the width and height of the pictures that it reads. Its weights tell it, unless it is the usual size.
    """
    inputs, outputs = ("image",), ("ball", "player", "box")

    def __init__(self, width=48, weights=None, body=SMALL, frame=USUAL):
        super().__init__()
        self.size = tuple(frame)
        self.example = ((1, 3, *self.size[::-1]),)
        if self.size != USUAL:
            self.register_buffer("frame", torch.tensor(self.size))
        self.norm, self.body = _Normalise(), _backbone(weights, body)
        self.lat = nn.ModuleList(nn.Conv2d(c, width, 1) for c in self.body.feature_info.channels()[1:])
        self.mix = nn.ModuleList(_sep(width, width) for _ in range(3))
        self.ball = nn.Sequential(_sep(width, width), nn.Conv2d(width, 1, 1))
        self.player = nn.Sequential(_sep(width, width), nn.Conv2d(width, 5, 1))
        for head in (self.ball, self.player):
            nn.init.constant_(head[-1].bias, 0)
            nn.init.constant_(head[-1].bias[:1], -4.6)

    def raw(self, image):
        """Logits, for training."""
        return self._read(self.body(self.norm(image)))

    def _read(self, layers):
        _, s4, s8, s16, s32 = layers
        x = self.lat[3](s32)
        for skip, lat, mix in ((s16, self.lat[2], self.mix[2]), (s8, self.lat[1], self.mix[1])):
            x = mix(F.interpolate(x, size=skip.shape[-2:], mode="nearest") + lat(skip))
        p = self.player(x)
        x = self.mix[0](F.interpolate(x, size=s4.shape[-2:], mode="nearest") + self.lat[0](s4))
        return self.ball(x), p[:, :1], torch.cat([p[:, 1:3], F.softplus(p[:, 3:]) * 8], 1)

    def forward(self, image):
        ball, player, box = self.raw(image)
        return ball.sigmoid(), player.sigmoid(), box


class _Wider(nn.Module):
    """Looks further around without getting smaller."""

    def __init__(self, width, dilation):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, groups=width, bias=False),
                                 nn.BatchNorm2d(width), nn.ReLU(), nn.Conv2d(width, width, 1, bias=False), nn.BatchNorm2d(width))

    def forward(self, x):
        return F.relu(x + self.net(x))


class PitchHead(nn.Module):
    """Where each marked point of the pitch is: for every point shares of 1 over the cells at 1/8 size.

    What is missing to 1 is the share for "not in this picture".
    """

    def __init__(self, wide=96, width=48, sees=(24, 48, 576)):
        super().__init__()
        c8, c16, c32 = sees
        self.lat32, self.whole = nn.Conv2d(c32, wide, 1), nn.Linear(c32, wide)
        self.lat16, self.lat8 = nn.Conv2d(c16, wide, 1), nn.Conv2d(c8, width, 1)
        self.mix16 = nn.Sequential(*[_Wider(wide, d) for d in (1, 2, 4)], nn.Conv2d(wide, width, 1))
        self.mix8 = nn.Sequential(_sep(width, width), _sep(width, width), nn.Conv2d(width, POINTS, 1))
        self.none = nn.Linear(c32, POINTS)

    def raw(self, s8, s16, s32):
        """Logits (N, POINTS, cells + 1); the last one stands for "not in this picture"."""
        mean = s32.mean((2, 3))
        x = self.lat32(s32) + self.whole(mean)[:, :, None, None]
        x = self.mix16(F.interpolate(x, size=s16.shape[-2:], mode="nearest") + self.lat16(s16))
        x = self.mix8(F.interpolate(x, size=s8.shape[-2:], mode="nearest") + self.lat8(s8))
        return torch.cat([x.flatten(2), self.none(mean)[:, :, None]], 2)

    def forward(self, s8, s16, s32):
        return self.raw(s8, s16, s32).softmax(2)[:, :, :-1].reshape(-1, POINTS, *s8.shape[-2:])


class PitchFinder(Locator):
    """The finder with the points of the pitch as a fourth answer, for one of EVERY images of the batch.

    The other three answers stay exactly as they are. The pitch is always looked at in the usual size: its lines are long and
    need no more pixels, and that is how the head has learned them.
    """
    outputs = ("ball", "player", "box", "pitch")

    def __init__(self, width=48, weights=None, body=SMALL, frame=USUAL):
        super().__init__(width, weights, body, frame)
        self.pitch = PitchHead(sees=self.body.feature_info.channels()[2:])

    def _looks(self, image, layers):
        """What the pitch head reads: layers of one of EVERY images, in the usual size."""
        if image.shape[-1] == 1.5 * FRAME_W:           # three pixels become two: the mean of what each one covers
            x = F.avg_pool2d(F.interpolate(image[::EVERY], scale_factor=2, mode="nearest"), 3)
            return self.body(self.norm(x))[2:]
        return [x[::EVERY] for x in layers[2:]]

    def raw(self, image):
        """Logits, for training."""
        layers = self.body(self.norm(image))
        return *self._read(layers), self.pitch.raw(*self._looks(image, layers))

    def forward(self, image):
        layers = self.body(self.norm(image))
        ball, player, box = self._read(layers)
        return ball.sigmoid(), player.sigmoid(), box, self.pitch(*self._looks(image, layers))


class RoleHead(nn.Module):
    """What somebody is whose middle lies in each cell at 1/8 size: chances of KINDS.

    A referee is who wears what nobody else does, so each cell is compared with the likeliest people of its picture.
    """
    CROWD = 40                                     # people that everybody is compared with

    def __init__(self, sees, width=64, wide=96):
        super().__init__()
        c4, c8, c16, c32 = sees
        self.near = nn.Sequential(nn.Conv2d(c4, width, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        self.lat8, self.lat16, self.lat32 = nn.Conv2d(c8, width, 1), nn.Conv2d(c16, wide, 1), nn.Conv2d(c32, wide, 1)
        self.around = nn.Sequential(*[_Wider(wide, d) for d in (1, 2, 4)], nn.Conv2d(wide, width, 1))
        self.mix = _sep(width, width)
        self.ask, self.key, self.value = (nn.Linear(width, width) for _ in range(3))
        self.join = nn.Sequential(nn.Linear(3 * width, wide), nn.ReLU(), nn.Dropout(0.1), nn.Linear(wide, len(KINDS)))

    def raw(self, s4, s8, s16, s32, heat):
        """Logits. heat: how sure the finder is that the middle of a person lies in each cell (N, 1, rows, columns)."""
        x = F.interpolate(self.lat32(s32), size=s16.shape[-2:], mode="nearest") + self.lat16(s16)
        x = F.interpolate(self.around(x), size=s8.shape[-2:], mode="nearest") + self.lat8(s8) + self.near(s4)
        x = self.mix(x)
        n, width, rows, columns = x.shape
        peak = heat * (heat >= F.max_pool2d(heat, 3, 1, 1))
        sure, at = peak.flatten(1).topk(self.CROWD, 1)
        x = x.flatten(2).transpose(1, 2)
        them = x.gather(1, at[:, :, None].expand(-1, -1, width))
        like = self.ask(x) @ self.key(them).transpose(1, 2) / width ** 0.5
        like = (like + sure.clamp(min=1e-4).log()[:, None]).softmax(2)
        others = like @ self.value(them)
        return self.join(torch.cat([x, others, x * others], 2)).transpose(1, 2).reshape(n, len(KINDS), rows, columns)

    def forward(self, s4, s8, s16, s32, heat):
        return self.raw(s4, s8, s16, s32, heat).softmax(1)


class RoleFinder(PitchFinder):
    """The finder that also says what everybody is, as a fifth answer. The other four stay exactly as they are."""
    outputs = ("ball", "player", "box", "pitch", "role")

    def __init__(self, width=48, weights=None, body=SMALL, frame=USUAL):
        super().__init__(width, weights, body, frame)
        self.role = RoleHead(self.body.feature_info.channels()[1:])

    def raw(self, image):
        layers = self.body(self.norm(image))
        ball, player, box = self._read(layers)
        pitch = self.pitch.raw(*self._looks(image, layers))
        return ball, player, box, pitch, self.role.raw(*layers[1:], player.sigmoid().detach())

    def forward(self, image):
        layers = self.body(self.norm(image))
        ball, player, box = self._read(layers)
        player = player.sigmoid()
        return ball.sigmoid(), player, box, self.pitch(*self._looks(image, layers)), self.role(*layers[1:], player)


def backbone_of(weights):
    """SMALL or BIG: which finder these weights belong to."""
    return SMALL if weights["lat.3.weight"].shape[1] == 576 else BIG


def finder(weights):
    """The finder that these weights belong to: small or big, and what it can answer."""
    heads = {name.split(".")[0] for name in weights}
    kind = RoleFinder if "role" in heads else PitchFinder if "pitch" in heads else Locator
    net = kind(body=backbone_of(weights), frame=weights["frame"].tolist() if "frame" in weights else USUAL)
    net.load_state_dict(weights)
    return net


class Encoder(nn.Module):
    """One vector per image from a sharp crop at the ball and a small view of the whole picture."""
    inputs, outputs = ("crop", "overview"), ("feature",)
    example = ((1, 3, 128, 128), (1, 3, 112, 200))

    def __init__(self, dim=256, weights=None):
        super().__init__()
        self.dim, self.norm = dim, _Normalise()
        self.near, self.far = _backbone(weights), _backbone(weights)
        self.near_out, self.far_out = nn.Conv2d(576, 64, 1), nn.Conv2d(576, 48, 1)
        self.join = nn.Sequential(nn.Hardswish(), nn.Linear(64 * 16 + 48 * 28, dim), nn.LayerNorm(dim))

    def forward(self, crop, overview):
        a = self.near_out(self.near(self.norm(crop))[-1]).flatten(1)
        b = self.far_out(self.far(self.norm(overview))[-1]).flatten(1)
        return self.join(torch.cat([a, b], 1))


class _Block(nn.Module):
    def __init__(self, width, dilation, drop):
        super().__init__()
        self.conv = nn.Conv1d(width, width * 2, 3, padding=dilation, dilation=dilation)
        self.out, self.norm, self.drop = nn.Linear(width, width), nn.LayerNorm(width), nn.Dropout(drop)

    def forward(self, x):
        a, b = self.conv(self.norm(x).transpose(1, 2)).transpose(1, 2).chunk(2, -1)
        return x + self.drop(self.out(a * b.sigmoid()))


class Temporal(nn.Module):
    """Reads the sequence of image vectors and answers every question at every image."""
    inputs, outputs = ("sequence",), ("action", "offset", "length", "success", "on_target", "restart")

    def __init__(self, dim=256, width=192, drop=0.2):
        super().__init__()
        self.dim = dim
        self.enter = nn.Sequential(nn.Linear(dim + 4, width), nn.Dropout(drop))
        self.blocks = nn.Sequential(*[_Block(width, d, drop) for d in (1, 2, 4, 8, 16, 32, 1, 2, 4, 8)])
        self.norm = nn.LayerNorm(width)
        self.sizes = (len(ACTIONS) + 1, 1, len(LENGTHS), 1, 1, len(RESTARTS) + 1)
        self.head = nn.Linear(width, sum(self.sizes))

    @property
    def example(self):
        return ((1, 256, self.dim + 4),)

    def forward(self, sequence):
        action, offset, length, success, target, restart = self.head(
            self.norm(self.blocks(self.enter(sequence)))).split(self.sizes, -1)
        return action, offset.squeeze(-1), length, success.squeeze(-1), target.squeeze(-1), restart


class _Wide(nn.Module):
    """Three times as wide inside, one filter for each channel."""

    def __init__(self, cin, cout, step=1):
        super().__init__()
        wide, self.same = 3 * cin, cin == cout and step == 1
        self.body = nn.Sequential(nn.Conv2d(cin, wide, 1, bias=False), nn.BatchNorm2d(wide), nn.ReLU(),
                                  nn.Conv2d(wide, wide, 3, step, 1, groups=wide, bias=False), nn.BatchNorm2d(wide), nn.ReLU(),
                                  nn.Conv2d(wide, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return x + self.body(x) if self.same else self.body(x)


class Closer(nn.Module):
    """How much one person looks like each of schema.KINDS, from a picture as closer.cut() gives it, blue first."""
    inputs, outputs, example = ("person",), ("kind",), ((1, 3, *PERSON),)
    ROWS = 6                   # head, chest, belt, legs, socks and ground are told apart

    def __init__(self, width=24):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, 2, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        self.body = nn.Sequential(_Wide(w, w), _Wide(w, 2 * w, 2), _Wide(2 * w, 2 * w), _Wide(2 * w, 3 * w, 2), _Wide(3 * w, 3 * w),
                                  _Wide(3 * w, 3 * w), _Wide(3 * w, 5 * w, 2), _Wide(5 * w, 5 * w))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(5 * w * self.ROWS, len(KINDS)))

    def forward(self, person):
        x = self.body(self.stem((person - 0.45) / 0.25))
        return self.head(F.adaptive_avg_pool2d(x, (self.ROWS, 1)).flatten(1))
