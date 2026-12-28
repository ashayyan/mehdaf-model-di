"""Every test picture carries its own number as eight black or white bars, so a test can read back which one it got."""
from fractions import Fraction

import av
import numpy as np
import pytest

from onball.video import VideoReader

W, H = 320, 180
BARS = 8


def picture(number, width=W, height=H):
    image = np.zeros((height, width, 3), np.uint8)
    for bit in range(BARS):
        image[:, bit * width // BARS:(bit + 1) * width // BARS] = 255 * (number >> bit & 1)
    return image


def number(image):
    middle = image[image.shape[0] // 2]
    return sum(int(middle[int((bit + 0.5) * len(middle) / BARS)].mean() > 127) << bit for bit in range(BARS))


def make_clip(path, times, width=W, height=H, codec="mpeg4", rate=25, pixel_shape=None, first=0.0, turned=0,
              options=None):
    """Write one numbered picture at each of the given times (seconds)."""
    with av.open(str(path), "w", options=options or {}) as out:
        stream = out.add_stream(codec, rate=rate, options={"g": "12", "bf": "2"})
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt = width, height, "yuv420p" if width % 2 == 0 else "yuv444p"
        coder.time_base, coder.thread_count = Fraction(1, 12000), 1
        if pixel_shape:
            coder.sample_aspect_ratio = pixel_shape
        if turned:
            stream.set_display_rotation(turned)
        for n, time in enumerate(times):
            frame = av.VideoFrame.from_ndarray(picture(n, width, height), format="rgb24")
            frame.pts, frame.time_base = round((time + first) * 12000), Fraction(1, 12000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    return path


def steady(fps, count):
    return [n / fps for n in range(count)]


def shown(times, asked):
    """Number of the picture on screen at the asked time."""
    return max(int(np.searchsorted(times, asked + 1e-3, side="right")) - 1, 0)


UNEVEN = list(np.cumsum([0] + [0.02, 0.05, 0.11, 0.033, 0.3, 0.017] * 12))


@pytest.mark.parametrize("times,suffix", [(steady(25, 60), "mp4"), (steady(50, 120), "mp4"), (steady(10, 40), "mp4"),
                                          (steady(60000 / 1001, 130), "mkv"), (UNEVEN, "mkv"), (UNEVEN, "mp4")])
def test_pictures_are_those_on_screen_at_each_time(tmp_path, times, suffix):
    with VideoReader(make_clip(tmp_path / f"a.{suffix}", times)) as video:
        got = [(t, number(p)) for t, p in video.frames(rate=12.5)]
        assert video.error is None
    assert [t for t, _ in got] == pytest.approx([k / 12.5 for k in range(len(got))])
    assert got[-1][0] == pytest.approx(times[-1], abs=0.12)
    assert [n for _, n in got] == [shown(times, t) for t, _ in got]


def test_time_starts_at_the_first_picture(tmp_path):
    """Broadcast recordings often start at a clock time other than zero."""
    with VideoReader(make_clip(tmp_path / "a.ts", steady(25, 50), first=30.0)) as video:
        assert [number(p) for _, p in video.frames()] == list(range(0, 50, 2))
        assert [number(video.at(t)) for t in (1.0, 0.0, 1.96)] == [25, 0, 49]


def test_start_and_end(tmp_path):
    with VideoReader(make_clip(tmp_path / "a.mp4", steady(25, 100))) as video:
        got = [(round(t, 2), number(p)) for t, p in video.frames(start_s=2.0, end_s=2.4)]
    assert got == [(2.0, 50), (2.08, 52), (2.16, 54), (2.24, 56), (2.32, 58)]


@pytest.mark.parametrize("codec,suffix", [("mpeg4", "mp4"), ("libx264", "mp4"), ("libx264", "ts")])
@pytest.mark.parametrize("times", [steady(50, 200), UNEVEN])
def test_jumping_gives_the_same_picture_as_reading_through(tmp_path, codec, suffix, times):
    if codec not in av.codecs_available:
        pytest.skip(f"no {codec} encoder here")
    with VideoReader(make_clip(tmp_path / f"a.{suffix}", times, codec=codec)) as video:
        read = list(video.frames())
        for i in np.random.default_rng(0).permutation(len(read))[:20]:
            time, expected = read[i]
            assert np.array_equal(video.at(time, size=(640, 360)), expected)


def test_jumping_while_reading_through_does_not_disturb_it(tmp_path):
    with VideoReader(make_clip(tmp_path / "a.mp4", steady(25, 50))) as video:
        got = []
        for _, p in video.frames():
            got.append(number(p))
            video.at(0.4)
    assert got == list(range(0, 50, 2))


def test_times_outside_the_video_give_the_nearest_picture(tmp_path):
    with VideoReader(make_clip(tmp_path / "a.mp4", steady(25, 50))) as video:
        assert [number(video.at(t)) for t in (-3, 900, 1.0)] == [0, 49, 25]


def test_strip_starts_at_the_moment_and_ends_with_the_video(tmp_path):
    with VideoReader(make_clip(tmp_path / "a.mp4", steady(25, 100))) as video:
        strip = video.strip(0.4, count=12, spacing_s=0.25, size=(160, 90))
        assert [t for t, _ in strip] == pytest.approx([0.4 + 0.25 * i for i in range(12)])
        assert [number(p) for _, p in strip] == [shown(steady(25, 100), t) for t, _ in strip]
        assert strip[0][1].shape == (90, 160, 3)
        assert [number(p) for _, p in video.strip(3.5)] == [87, 93]


def test_narrow_video_gets_black_bars(tmp_path):
    with VideoReader(make_clip(tmp_path / "a.mp4", [n / 25 for n in range(5)] + [0.2], width=160, height=120)) as video:
        picture = video.at(0.12, size=(640, 360))    # number 3: the two left bars are white
    assert picture.shape == (360, 640, 3) and picture.dtype == np.uint8
    assert picture[:, :80].max() == 0 and picture[:, 560:].max() == 0
    assert picture[:, 84:196].min() > 200 and picture[:, 210:556].max() < 50


def test_wide_pixels_are_shown_at_their_real_shape(tmp_path):
    """1440x1080 broadcast video is meant to be seen at 16:9."""
    clip = make_clip(tmp_path / "a.mp4", steady(25, 5), width=144, height=108, pixel_shape=Fraction(4, 3))
    with VideoReader(clip) as video:
        assert (video.width, video.height) == (192, 108)
        assert video.at(0).shape == (108, 192, 3)
        assert video.at(0.12, size=(640, 360))[:, :150].min() > 200


def test_pixel_shape_that_only_the_container_knows(tmp_path):
    if "libx264" not in av.codecs_available:
        pytest.skip("no libx264 encoder here")
    clip, wide = make_clip(tmp_path / "a.mp4", steady(25, 5), codec="libx264"), tmp_path / "wide.mp4"
    with av.open(str(clip)) as source, av.open(str(wide), "w") as out:
        stream = out.add_stream_from_template(source.streams.video[0])
        stream.sample_aspect_ratio = Fraction(4, 3)
        for packet in source.demux(video=0):
            if packet.dts is not None:
                packet.stream = stream
                out.mux(packet)
    with VideoReader(wide) as video:
        assert (video.width, video.height) == (427, 180)


def test_phone_video_is_shown_upright(tmp_path):
    with VideoReader(make_clip(tmp_path / "a.mp4", steady(25, 5), turned=180)) as video:
        assert (video.width, video.height) == (W, H)
        assert number(video.at(0.04)[:, ::-1]) == 1
    with VideoReader(make_clip(tmp_path / "b.mp4", steady(25, 5), turned=90)) as video:    # anticlockwise
        assert (video.width, video.height) == (H, W)
        picture = video.at(0.04)
        assert picture.shape == (W, H, 3) and picture[-30:].min() > 200 and picture[:-50].max() < 50
        assert video.at(0.04, size=(640, 360)).shape == (360, 640, 3)


def test_odd_sizes(tmp_path):
    with VideoReader(make_clip(tmp_path / "a.mkv", steady(25, 9), width=321, height=181, codec="ffv1")) as video:
        assert video.at(0.2).shape == (181, 321, 3)
        assert [number(p) for _, p in video.frames(size=(641, 361))] == [0, 2, 4, 6, 8]


def test_properties(tmp_path):
    with VideoReader(make_clip(tmp_path / "a.mp4", steady(50, 100), rate=50)) as video:
        assert (video.width, video.height, video.error) == (W, H, None)
        assert video.fps == pytest.approx(50) and video.duration_s == pytest.approx(2.0, abs=0.05)


def test_live_recording_without_a_stored_length(tmp_path):
    with VideoReader(make_clip(tmp_path / "a.mkv", steady(25, 50), options={"live": "1"})) as video:
        assert video.duration_s == pytest.approx(2.0, abs=0.05)
        assert number(video.at(1.0)) == 25 and len(list(video.frames())) == 25 and video.error is None


def test_bare_stream_without_times(tmp_path):
    with VideoReader(make_clip(tmp_path / "a.m4v", steady(25, 50))) as video:
        assert [number(p) for _, p in video.frames()] == list(range(0, 50, 2))
        assert [number(video.at(t)) for t in (1.0, 0.2, 1.8)] == [25, 5, 45]


def make_avi(path, count, codec="mpeg4"):
    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=25, options={"g": "12", "bf": "2"})
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt = W, H, "yuv420p"
        for n in range(count):
            frame = av.VideoFrame.from_ndarray(picture(n), format="rgb24")
            frame.pts = n
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    return path


@pytest.mark.parametrize("codec", ["mpeg4", "libx264"])
def test_avi_stores_pictures_out_of_order(tmp_path, codec):
    """AVI only has the order of decoding, which is not the order on screen."""
    if codec not in av.codecs_available:
        pytest.skip(f"no {codec} encoder here")
    path, times = make_avi(tmp_path / "a.avi", 100, codec), steady(25, 100)
    with VideoReader(path) as video:
        assert [number(p) for _, p in video.frames()] == list(range(0, 100, 2))
        assert [number(p) for _, p in video.frames(start_s=2.0)] == list(range(50, 100, 2))
        assert [number(video.at(t)) for t in (1.0, 0.0, 2.04, 3.9)] == [shown(times, t) for t in (1.0, 0.0, 2.04, 3.9)]


def test_damage_in_an_avi_does_not_move_the_times_after_it(tmp_path):
    """Lost pictures are not numbered while reading, so the times must come from the index at the end of the file."""
    data = bytearray(make_avi(tmp_path / "a.avi", 250).read_bytes())
    data[len(data) * 2 // 5:len(data) * 2 // 5 + 8192] = np.random.default_rng(0).bytes(8192)
    (tmp_path / "broken.avi").write_bytes(data)
    with VideoReader(tmp_path / "broken.avi") as video:
        got = [number(p) for _, p in video.frames()]
        assert len(got) == 125 and got[-25:] == list(range(200, 250, 2))
        assert number(video.at(8.0)) == 200 and "damaged" in video.error


def test_pictures_lost_from_an_avi_are_reported(tmp_path):
    """The decoder does not notice when a packet cannot be found in the file, but the index does."""
    data = make_avi(tmp_path / "a.avi", 100).read_bytes()
    with VideoReader(tmp_path / "a.avi") as video:
        assert len(list(video.frames())) == 50 and video.error is None
    start = -1
    for _ in range(51):
        start = data.index(b"00dc", start + 1)
    (tmp_path / "broken.avi").write_bytes(data[:start] + bytes(4) + data[start + 4:])
    with VideoReader(tmp_path / "broken.avi") as video:
        assert len(list(video.frames())) == 50
        assert "damaged" in video.error


@pytest.mark.parametrize("wrong_s,place,near", [(1200, 98, "3.9 s"), (2, 98, "3.9 s"), (1200, 238, "9.6 s")])
def test_one_wrong_time_does_not_freeze_the_picture(tmp_path, wrong_s, place, near):
    """A reception error in a TV recording can put one picture far ahead of its neighbours. 238 is shown last."""
    clip = make_clip(tmp_path / "a.ts", steady(25, 240))
    with av.open(str(clip)) as source, av.open(str(tmp_path / "b.ts"), "w") as out:
        stream = out.add_stream_from_template(source.streams.video[0])
        for n, packet in enumerate(p for p in source.demux(video=0) if p.dts is not None):
            packet.pts += wrong_s * 90000 * (n == place)
            packet.stream = stream
            out.mux(packet)
    with VideoReader(tmp_path / "b.ts") as video:
        got = [number(p) for _, (_, p) in zip(range(500), video.frames())]
        assert len(got) == 120 and np.abs(np.array(got) - range(0, 240, 2)).max() <= 1
        assert f"damaged near {near}" in video.error


def test_a_real_gap_between_pictures_is_kept(tmp_path):
    times = steady(25, 25) + [3 + t for t in steady(25, 25)] + [6.0]       # the last one stands alone
    with VideoReader(make_clip(tmp_path / "a.mkv", times)) as video:
        assert [number(p) for _, p in video.frames()] == [shown(times, k / 12.5) for k in range(76)]
        assert number(video.at(2.5)) == 24 and video.error is None


@pytest.mark.parametrize("second_start", [100.0, 0.0])
def test_joined_recordings_whose_clock_goes_back_are_reported(tmp_path, second_start):
    """The first part is read; the rest has no usable times. It must neither freeze for hours nor pass unnoticed."""
    first = make_clip(tmp_path / "1.ts", steady(25, 100), first=100.0).read_bytes()
    second = make_clip(tmp_path / "2.ts", steady(25, 100), first=second_start).read_bytes()
    joined = tmp_path / "joined.ts"
    joined.write_bytes(first + second)
    with VideoReader(joined) as video:
        got = [number(p) for _, (_, p) in zip(range(500), video.frames())]
        assert got == list(range(0, 100, 2))
        assert "joined.ts" in video.error and "4.0 s" in video.error
        assert video.done_s == pytest.approx(4.0, abs=0.1)


def test_picture_shape_that_changes_is_not_stretched(tmp_path):
    first = make_clip(tmp_path / "1.ts", steady(25, 25)).read_bytes()
    second = make_clip(tmp_path / "2.ts", steady(25, 25), width=160, height=120, first=1.0).read_bytes()
    (tmp_path / "a.ts").write_bytes(first + second)
    with VideoReader(tmp_path / "a.ts") as video:
        pictures = [p for _, p in video.frames()]
    assert pictures[5].shape == pictures[-1].shape == (360, 640, 3)
    assert number(pictures[5]) == 10
    assert number(pictures[-1][:, 80:560]) == 24 and pictures[-1][:, :80].max() == 0


def test_colours_of_hd_video_without_a_colour_label(tmp_path):
    """Players take such video as BT.709 when it is HD and as BT.601 when it is small."""
    for width, height, standard in ((1280, 720, "ITU709"), (640, 360, "ITU601")):
        red = np.full((height, width, 3), (200, 40, 40), np.uint8)
        path = tmp_path / f"{height}.mp4"
        with av.open(str(path), "w") as out:
            stream = out.add_stream("mpeg4", rate=25)
            coder = stream.codec_context
            coder.width, coder.height, coder.pix_fmt = width, height, "yuv420p"
            frame = av.VideoFrame.from_ndarray(red, format="rgb24").reformat(format="yuv420p", dst_colorspace=standard)
            frame.pts = 0
            out.mux(stream.encode(frame))
            out.mux(stream.encode(None))
        with VideoReader(path) as video:
            assert np.abs(video.at(0)[height // 2, width // 2].astype(int) - (200, 40, 40)).max() <= 6


def test_cut_short_file_gives_what_is_there_and_says_where_it_ends(tmp_path):
    whole = make_clip(tmp_path / "a.mkv", steady(25, 200))
    cut = tmp_path / "cut.mkv"
    cut.write_bytes(whole.read_bytes()[:whole.stat().st_size // 2])
    with VideoReader(cut) as video:
        got = [number(p) for _, p in video.frames()]
        assert 30 < len(got) < 70 and got == list(range(0, 2 * len(got), 2))
        assert f"{video.done_s:.1f} s" in video.error and "8.0 s" in video.error
        assert video.done_s == pytest.approx(len(got) / 12.5, abs=0.1)
        assert number(video.at(7.5)) in (got[-1], got[-1] + 1)


def test_sound_that_runs_on_is_not_a_missing_picture(tmp_path):
    """FLV only stores the length of the whole file, sound included."""
    path = tmp_path / "a.flv"
    with av.open(str(path), "w") as out:
        stream, sound = out.add_stream("flv1", rate=25), out.add_stream("aac", rate=44100, layout="mono")
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt = W, H, "yuv420p"
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 1024), np.float32), format="fltp", layout="mono")
        frame.sample_rate = 44100
        for n in range(9 * 43):                       # 9 s of sound, 5 s of pictures
            if n % 43 < 25 and n < 5 * 43:
                image = av.VideoFrame.from_ndarray(picture(n // 43 * 25 + n % 43), format="rgb24")
                image.pts = n // 43 * 25 + n % 43
                out.mux(stream.encode(image))
            frame.pts = n * 1024
            out.mux(sound.encode(frame))
        out.mux(stream.encode(None))
        out.mux(sound.encode(None))
    with VideoReader(path) as video:
        assert len(list(video.frames())) in (62, 63)
        assert video.error is None and video.duration_s == pytest.approx(5.0, abs=0.1)
    (tmp_path / "cut.flv").write_bytes(path.read_bytes()[:path.stat().st_size // 2])
    with VideoReader(tmp_path / "cut.flv") as video:
        list(video.frames())
        assert video.duration_s > 8.5 and f"up to {video.done_s:.1f} s of" in video.error


def test_damage_in_the_middle_is_reported_and_reading_goes_on(tmp_path):
    whole = make_clip(tmp_path / "a.mp4", steady(25, 200))
    data = bytearray(whole.read_bytes())
    data[len(data) * 2 // 5:len(data) // 2] = bytes(len(data) // 2 - len(data) * 2 // 5)
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(data)
    with VideoReader(broken) as video:
        got = [number(p) for _, p in video.frames()]
        assert len(got) == 100 and got[-10:] == list(range(180, 200, 2))
        assert "damaged" in video.error


@pytest.mark.parametrize("suffix", ["mkv", "ts"])
def test_damage_that_the_decoder_hides_is_reported_too(tmp_path, suffix):
    data = bytearray(make_clip(tmp_path / f"a.{suffix}", steady(25, 200)).read_bytes())
    size = len(data)
    data[size * 2 // 5:size * 2 // 5 + size // 20] = np.random.default_rng(0).bytes(size // 20)
    (tmp_path / f"broken.{suffix}").write_bytes(data)
    with VideoReader(tmp_path / f"broken.{suffix}") as video:
        assert len(list(video.frames())) == 100
        assert "damaged" in video.error


def test_reading_part_of_a_good_file_is_not_an_error(tmp_path):
    with VideoReader(make_clip(tmp_path / "a.mp4", steady(25, 200))) as video:
        next(video.frames())
        list(video.frames(end_s=1.0))
        assert video.error is None


def test_arabic_name_with_spaces(tmp_path):
    folder = tmp_path / "مباريات الموسم"
    folder.mkdir()
    with VideoReader(make_clip(folder / "مباراة 1.mp4", steady(25, 5))) as video:
        assert number(video.at(0.12)) == 3


def test_files_without_video_are_refused_by_name(tmp_path):
    text = tmp_path / "notes 1.mp4"
    text.write_text("not a video")
    sound = tmp_path / "sound.wav"
    with av.open(str(sound), "w") as out:
        stream = out.add_stream("pcm_s16le", rate=8000, layout="mono")
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 800), np.int16), format="s16", layout="mono")
        frame.sample_rate = 8000
        out.mux(stream.encode(frame))
    song = tmp_path / "song.mp3"             # its only picture is the cover
    with av.open(str(song), "w") as out:
        cover = out.add_stream("mjpeg", rate=1)
        coder = cover.codec_context
        coder.width, coder.height, coder.pix_fmt = W, H, "yuvj420p"
        cover.disposition = av.stream.Disposition.attached_pic
        stream = out.add_stream("mp3", rate=44100, layout="stereo")
        frame = av.VideoFrame.from_ndarray(picture(1), format="rgb24")
        frame.pts = 0
        out.mux(cover.encode(frame))
        out.mux(cover.encode(None))
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 2304), np.int16), format="s16", layout="stereo")
        frame.sample_rate = 44100
        out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    for path in (text, sound, song):
        with pytest.raises(ValueError, match=path.name):
            VideoReader(path)
    with pytest.raises(FileNotFoundError, match="gone.mp4"):
        VideoReader(tmp_path / "gone.mp4")


def test_every_few_pictures_a_larger_one_comes_along(tmp_path):
    with VideoReader(make_clip(tmp_path / "a.mp4", steady(25, 60), width=960, height=540)) as video:
        got = list(video.frames(size=(320, 180), closer=(6, (960, 540))))
        assert video.error is None and len(got) == 30
        assert [number(p) for _, p, _ in got] == list(range(0, 60, 2))
        assert all(p.shape == (180, 320, 3) for _, p, _ in got)
        large = {k: p for k, (_, _, p) in enumerate(got) if p is not None}
        assert list(large) == [0, 6, 12, 18, 24] and [number(p) for p in large.values()] == [0, 12, 24, 36, 48]
        assert all(p.shape == (540, 960, 3) for p in large.values())
        later = list(video.frames(size=(320, 180), start_s=0.4, end_s=1.2, closer=(6, (960, 540))))
        assert [k for k, (_, _, p) in enumerate(later) if p is not None] == [1, 7]       # counted from the start of the video


def test_the_larger_picture_is_as_sharp_as_the_recording_is_at_that_time(tmp_path):
    first = make_clip(tmp_path / "1.ts", steady(25, 25)).read_bytes()
    second = make_clip(tmp_path / "2.ts", steady(25, 25), width=2 * W, height=2 * H, first=1.0).read_bytes()
    (tmp_path / "a.ts").write_bytes(first + second)
    with VideoReader(tmp_path / "a.ts") as video:
        got = [p.shape for *_, p in video.frames(size=(320, 180), closer=(6, lambda width, height: (width, height))) if p is not None]
        assert got[0] == (H, W, 3) and got[-1] == (2 * H, 2 * W, 3), got
