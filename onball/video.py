"""Read pictures from a video file by the time at which they are on screen."""
from itertools import count
from math import ceil
from pathlib import Path

import av
import numpy as np
from av.stream import Disposition
from av.video.reformatter import Colorspace, VideoReformatter

from onball.schema import FPS, FRAME_H, FRAME_W

SAME_TIME_S = 1e-3      # some files round picture times to a millisecond
MISSING_S = 1.0         # a video that ends this much early is reported as cut short
# Times that jump further than this are wrong, as in files that were just joined. One picture more than BACK_S ahead is
# only believed if the next one is there too.
BACK_S, AHEAD_S = 1.0, 3600.0
UNLABELLED = 2                      # colour standard "not stated"


class _Decoder:
    """One open copy of the file, read forwards from any moment."""

    def __init__(self, path):
        self.path = path
        self._open()
        self.ahead, self.index = 0, {}
        if self.file.format.name == "avi":   # numbers pictures by decoding, which runs ahead of the screen
            # the index gives the place of the 8 bytes before each packet, and its true number
            self.index = {e.pos + 8: e.timestamp for e in self.stream.index_entries}
            self.fresh = False
            first = next(self._decode(lambda *_, **__: None, jumped=False), None)
            self.ahead = first[2].dts or 0 if first else 0

    def _open(self):
        self.file = av.open(str(self.path))
        self.fresh = True
        self.stream = self.file.streams.best("video")
        if self.stream and self.stream.disposition & Disposition.attached_pic:
            self.stream = None               # the cover of a song
        self.coder = self.stream.codec_context if self.stream else None
        if self.coder is None or not self.coder.width:
            self.file.close()
            raise ValueError(f"no video in {self.path}")
        self.coder.thread_type = "AUTO"      # several pictures at once where the format allows it
        self.fps = float(self.stream.average_rate or self.stream.guessed_rate or 25)

    def close(self):
        self.file.close()

    def read(self, time_s, damaged):
        """Yield (time_s, end_s, picture) from the picture on screen at time_s to the end of the file.

        damaged(time_s) is called for each part that cannot be decoded, damaged(time_s, jump=True) for pictures left
        out because their time is impossible.
        """
        back = 0.0
        while True:
            from_start = time_s - back <= 0 or not self._seek(time_s - back)
            if from_start and not self.fresh:
                self.close()
                self._open()
            self.fresh = False
            pictures = self._decode(damaged, jumped=not from_start)
            first = next(pictures, None)
            if from_start or first is not None and first[0] <= time_s + SAME_TIME_S:
                break
            back = back * 2 or 1.0           # the jump landed too late, or on pictures without a time
        if first is not None:
            yield first
            yield from pictures

    def _seek(self, time_s):
        try:
            self.file.seek(int(time_s / self.stream.time_base) + (self.stream.start_time or 0), stream=self.stream)
        except av.FFmpegError:
            return False
        self.fresh = False
        return True

    def _decode(self, damaged, jumped):
        zero, unit = self.stream.start_time or 0, self.stream.time_base
        end, wait_for_key = None, jumped
        held = None                          # a picture far ahead of the one before it: a gap, or a wrong time?
        length, missed = self.stream.duration, 0        # missed: packets of an AVI that could not be found
        packets = self.file.demux(self.stream)
        while True:
            try:
                packet = next(packets, None)
            except av.FFmpegError:           # the file itself cannot be followed any further
                damaged(end or 0.0)
                packet = None
            if packet is None:
                if held and length and held[0] > length * unit + BACK_S:     # far past the stated end of the file
                    damaged(end)
                elif held:
                    yield held
                return
            if wait_for_key and packet.size and not packet.is_keyframe:
                continue                     # pictures before the first complete one would be garbled
            wait_for_key = False
            if packet.pos in self.index:     # reading only counts the packets it finds, so not those that are damaged
                before, missed = missed, self.index[packet.pos] - (packet.dts or 0)
                if missed > before and end is not None:
                    damaged(end)
                packet.dts = self.index[packet.pos]
            try:
                pictures = packet.decode()
            except av.FFmpegError:
                if end is not None:          # broken pictures right after a jump are normal
                    damaged(end)
                continue
            for picture in pictures:
                stored = self._stored_time(picture)
                time = None if stored is None else float((stored - zero) * unit)
                if held:
                    if time is None or time >= held[0] - BACK_S:     # the video does go on from there
                        end = held[1]
                        yield held
                    else:
                        damaged(end)
                    held = None
                if time is None:
                    if jumped and end is None:
                        continue
                    time = end or 0.0        # no time stored: it follows the picture before it
                elif end is not None and not end - BACK_S <= time <= end + AHEAD_S:
                    damaged(end, jump=True)
                    continue
                if end is not None and (picture.is_corrupt or packet.is_corrupt):
                    damaged(end)
                stop = time + (float(picture.duration * unit) if picture.duration else 1 / self.fps)
                if end is not None and time > end + BACK_S:
                    held = time, stop, picture
                    continue
                end = stop
                yield time, stop, picture

    def _stored_time(self, picture):
        if self.file.format.name != "avi":
            return picture.pts
        return None if picture.dts is None else picture.dts - self.ahead


class VideoReader:
    """Pictures of a video file as RGB arrays. Times are seconds from the start of the picture stream.

    error is None, or says what could not be read; done_s is how far the video was found to be readable (None until
    its end was reached). Reading on is always possible. Every frames() call reads on its own, so at() may be used
    while it runs.
    """

    def __init__(self, path):
        self.path = Path(path).absolute()
        try:
            self._source = _Decoder(self.path)
        except FileNotFoundError:
            raise FileNotFoundError(f"no such file: {self.path}") from None
        except av.FFmpegError as e:
            raise ValueError(f"cannot read {self.path} as video: {e.strerror}") from e
        self.error, self.done_s, self._jumped = None, None, False
        self.width, self.height = self._shown_size()
        self.fps = self._source.fps
        self._with_sound = False             # duration_s is that of the whole file, whose sound may run on
        self.duration_s = self._duration()

    def _shown_size(self):
        """Size as people see it: pixels may be oblong and phones store video on its side."""
        first = next(self._source.read(0.0, self._damaged), None)
        if first is None:
            self.close()
            raise ValueError(f"no readable picture in {self.path}")
        picture = first[2]
        self._stored_size = picture.width, picture.height
        self._pixel_shape = self._source.stream.sample_aspect_ratio or self._source.coder.sample_aspect_ratio or 1
        return self._shape(picture)

    def _shape(self, picture):
        same = (picture.width, picture.height) == self._stored_size      # recordings of TV can change in the middle
        size = round(picture.width * (self._pixel_shape if same else 1)), picture.height
        return size[::-1] if picture.rotation % 180 else size

    def _duration(self):
        stream, file = self._source.stream, self._source.file
        if stream.duration:
            return float(stream.duration * stream.time_base)
        if stream.metadata.get("DURATION"):          # Matroska: 00:01:30.040000000
            hours, minutes, seconds = stream.metadata["DURATION"].split(":")
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        if file.duration:
            self._with_sound = True
            return file.duration / av.time_base
        ends = (p.pts + (p.duration or 0) for p in file.demux(stream) if p.pts is not None)    # a live recording
        return float((max(ends, default=0) - (stream.start_time or 0)) * stream.time_base)

    def _picture_length(self):
        """Length of the pictures if the file is complete, else duration_s. Goes through the whole file."""
        ends = {}
        try:
            with av.open(str(self.path)) as file:
                video = file.streams.best("video").index
                for p in file.demux():
                    if p.pts is not None:
                        end = float((p.pts + (p.duration or 0) - (p.stream.start_time or 0)) * p.time_base)
                        ends[p.stream_index] = max(end, ends.get(p.stream_index, 0.0))
        except av.FFmpegError:
            return self.duration_s
        complete = max(ends.values(), default=0.0) > self.duration_s - MISSING_S
        return ends.get(video, self.duration_s) if complete else self.duration_s

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._source.close()

    def _damaged(self, time_s, jump=False):
        if jump and not self._jumped:        # matters more than a scratch before it
            self._jumped = True
            self.error = (f"the clock in {self.path.name} jumps at {time_s:.1f} s, as when recordings are joined "
                          "end to end; pictures after that may be missing")
        self.error = self.error or f"{self.path.name} is damaged near {time_s:.1f} s"

    def _ended(self, end_s):
        self.done_s = end_s
        if self.duration_s - end_s > MISSING_S and self._with_sound:
            self._with_sound = False         # looked up only once
            self.duration_s = self._picture_length()
        if self.duration_s - end_s > MISSING_S and not self._jumped:
            self.error = f"{self.path.name} can only be read up to {end_s:.1f} s of {self.duration_s:.1f} s"

    def _pick(self, source, times, size, large=None):
        """Yield (time, picture on screen) for each of the rising times until the video ends.

        large(time) gives the size of one more picture for that time, or None. Then a third value holds that picture. It may
        also give a function that tells that size from the (width, height) which the video has at that time.
        """
        times = iter(times)
        time = next(times, None)
        if time is None:
            return
        scale, large_scale, shown, end = VideoReformatter(), VideoReformatter(), None, 0.0

        def result():
            if large is None:
                return time, self._fit(shown, size, scale)
            more = large(time)
            if callable(more):
                more = more(*self._shape(shown))
            return time, self._fit(shown, size, scale), more and self._fit(shown, more, large_scale)
        for start, stop, picture in source.read(time, self._damaged):
            while shown is not None and start > time + SAME_TIME_S:
                yield result()
                time = next(times, None)
                if time is None:
                    return
            shown, end = picture, stop
        self._ended(end)
        while shown is not None and time is not None and time < end - SAME_TIME_S:
            yield result()
            time = next(times, None)

    def frames(self, rate=FPS, size=(FRAME_W, FRAME_H), start_s=0.0, end_s=None, closer=None):
        """Yield (time_s, picture) at every k / rate from start_s up to, not including, end_s.

        closer=(n, size) adds a third value: where k is a multiple of n the same picture in that size, else None. size may
        be a function of the (width, height) of the video: recordings of TV can change in the middle.
        """
        source = _Decoder(self.path)
        try:
            first = max(ceil(start_s * rate - 1e-6), 0)
            steps = count(first) if end_s is None else range(first, ceil(end_s * rate - 1e-6))
            large = closer and (lambda time: None if round(time * rate) % closer[0] else closer[1])
            yield from self._pick(source, (k / rate for k in steps), size, large)
        finally:
            source.close()

    def at(self, time_s, size=None):
        """The picture on screen at time_s, or the nearest one when that is outside the video."""
        time_s = max(time_s, 0.0) if self.done_s is None else min(max(time_s, 0.0), self.done_s)
        shown, end = None, 0.0
        for start, stop, picture in self._source.read(time_s, self._damaged):
            if shown is not None and start > time_s + SAME_TIME_S:
                break
            shown, end = picture, stop
        else:
            self._ended(end)
        return self._fit(shown, size, VideoReformatter())

    def strip(self, time_s, count=12, spacing_s=0.25, size=None):
        """[(time_s, picture)] at time_s and every spacing_s after it; shorter when the video ends first."""
        first = max(time_s, 0.0)
        return list(self._pick(self._source, [first + i * spacing_s for i in range(count)], size))

    def _fit(self, picture, size, scale):
        """Scale straight from the stored colours to small RGB, centred on black when the shape differs."""
        width, height = size or (self.width, self.height)
        full_w, full_h = self._shape(picture)
        ratio = min(width / full_w, height / full_h)
        w, h = max(round(full_w * ratio), 1), max(round(full_h * ratio), 1)
        turns = round(picture.rotation / 90) % 4
        stored = (h, w) if turns % 2 else (w, h)
        # without a label, HD is BT.709 as in every player; the library would take BT.601
        colours = Colorspace.ITU709 if picture.colorspace == UNLABELLED and picture.height >= 720 else None
        image = scale.reformat(picture, *stored, "rgb24", src_colorspace=colours, interpolation="AREA",
                               threads=1).to_ndarray()
        if turns:
            image = np.ascontiguousarray(np.rot90(image, turns))
        if (w, h) == (width, height):
            return image
        canvas = np.zeros((height, width, 3), np.uint8)
        top, left = (height - h) // 2, (width - w) // 2
        canvas[top:top + h, left:left + w] = image
        return canvas
