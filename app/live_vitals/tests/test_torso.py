"""The app's respiratory-rate path - capture/torso.py and its hook in crops_from_video - on
synthetic frames and videos with known answers. Nothing here reads a store or a recording."""
import dataclasses
import inspect
import math

import cv2
import numpy as np
import pytest

from app.live_vitals.capture import session, torso
from app.live_vitals.capture.torso import (INDICATIVE_SHARE, MIN_TORSO_SHARE, TorsoStream,
                                           block_size, breathing_reading, reduced_size)
from app.live_vitals.scripts import check_rr
from app.live_vitals.signal.respiration import TorsoReading, torso_rate, torso_region
from app.live_vitals.tests import synth

BPM = 15.0


def torso_frame(i, fps, bpm=BPM, width=160, height=120, amplitude_px=1.5):
    """Frame i, BGR uint8: a torso whose shoulder edge and texture rise and fall by
    amplitude_px at bpm, its three channels in different proportions."""
    t = i / fps
    dy = amplitude_px * np.sin(2 * np.pi * bpm / 60.0 * t + 0.4)
    y = np.arange(height, dtype=np.float64)[:, None] - dy
    x = np.arange(width, dtype=np.float64)[None, :]
    shoulder = 1.0 / (1.0 + np.exp(-(y - 0.75 * height) / 2.5))
    texture = (np.sin(2 * np.pi * y / 17.0 + 0.7) * np.cos(2 * np.pi * x / 29.0)
               + 0.5 * np.sin(2 * np.pi * (y / 9.0 + x / 41.0)))
    grey = 90.0 + 70.0 * shoulder + 12.0 * texture
    return np.clip(np.rint(grey[..., None] * np.array([0.7, 0.85, 1.0])), 0, 255).astype(np.uint8)


def collected(fps=30.0, seconds=60.0, box_ry1=0.4, width=160, height=120, **scene):
    """A TorsoStream fed a synthetic capture frame by frame, as crops_from_video feeds it."""
    stream = TorsoStream()
    stream.begin((0.3, 0.05, 0.7, box_ry1), width, height, fps)
    for i in range(int(round(seconds * fps))):
        stream.add(torso_frame(i, fps, width=width, height=height, **scene), 1000.0 * i / fps)
    return stream


def quality(verdicts=None, notes=()):
    """A capture's quality with the given gate verdicts and (gate, level, note) notes."""
    gates = {**dict(framing="ACCEPT", face="ACCEPT", rate="ACCEPT", motion="ACCEPT"), **(verdicts or {})}
    return session.CaptureQuality(640, 480, 30.0, 30.0, 1800, 12, 12, "ACCEPT", 1.333, 0.0,
                                  gates=gates, gate_notes=list(notes))


@pytest.fixture(scope="module")
def minute():
    """A minute at 30 fps of a torso breathing at 15 breaths/min, collected once."""
    return collected()


def same(a, b):
    """Equal values, NaN equal to NaN, through dicts, lists and tuples."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _landscape_video(path, bpm=BPM, fps=20.0, seconds=60, width=320, height=240):
    """A landscape webcam framing at the app's 4:3: the suite's face in the upper part and,
    below it, a torso whose edge and texture rise and fall 3 px at bpm. Written with OpenCV
    (MJPG)."""
    face = synth.portrait()
    face_h = 150
    face_w = int(face_h * face.shape[1] / face.shape[0])
    face = cv2.resize(face, (face_w, face_h), interpolation=cv2.INTER_AREA)
    y = np.arange(height, dtype=np.float64)[:, None]
    x = np.arange(width, dtype=np.float64)[None, :]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    for i in range(int(fps * seconds)):
        moved = y - 3.0 * np.sin(2 * np.pi * bpm / 60.0 * i / fps)
        body = (90 + 60 / (1 + np.exp(-(moved - 200) / 4))
                + 15 * np.sin(2 * np.pi * moved / 19) * np.cos(2 * np.pi * x / 31))
        image = np.repeat(np.clip(body, 0, 255)[..., None], 3, axis=-1)
        image[:face_h] = 96.0
        image[:face_h, (width - face_w) // 2:(width - face_w) // 2 + face_w] = face
        writer.write(cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2BGR))
    writer.release()
    return path


# ------------------------------------------------------------------ the stream --

@pytest.mark.parametrize("size, expected", [((640, 480), (160, 120)), ((1280, 720), (213, 120)),
                                            ((480, 640), (120, 160)), ((480, 528), (120, 132)),
                                            ((1920, 1080), (213, 120)), ((320, 240), (160, 120))])
def test_reduced_size_keeps_the_aspect_with_a_120_px_short_side(size, expected):
    assert reduced_size(*size) == expected


@pytest.mark.parametrize("fps, block", [(30.0, 3), (29.86, 3), (60.0, 6), (24.0, 2), (20.0, 2),
                                        (25.0, 2), (15.0, 2), (14.0, 1), (4.0, 0), (0.0, 0),
                                        (float("nan"), 0)])
def test_block_size_brings_the_rate_nearest_10_fps(fps, block):
    assert block_size(fps) == block


def test_the_stream_reduces_as_check_rr_does(tmp_path):
    # check_rr.reduced_video produced the frames NB_P3_40's ladder was read from: the stream
    # must give the same numbers, cut below the face box, whatever the codec.
    path = tmp_path / "half_size.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (480, 528))
    for i in range(37):  # twelve blocks of three, and one frame over
        writer.write(torso_frame(i, 30.0, width=480, height=528, amplitude_px=6.0))
    writer.release()
    stream = TorsoStream()
    stream.begin((0.2, 0.1, 0.8, 0.42), 480, 528, 30.0)
    capture = cv2.VideoCapture(str(path))
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        stream.add(bgr, capture.get(cv2.CAP_PROP_POS_MSEC))
    capture.release()
    expected = check_rr.reduced_video(path, 4, 3)[0]
    top = int(np.ceil(0.42 * 132))
    assert stream.strip().shape == (12, 132 - top, 120, 3) == expected[:, top:].shape
    assert np.array_equal(stream.strip(), expected[:, top:])


def test_the_strip_reads_as_the_whole_frame():
    whole = np.stack([torso_frame(i, 10.0)[..., ::-1] for i in range(600)])
    top = int(np.ceil(0.4 * 120))
    from_whole, from_strip = torso_rate(whole, 0.4, 10.0), torso_rate(whole[:, top:], 0.0, 10.0)
    assert from_whole == from_strip and from_whole.rate_bpm == pytest.approx(BPM, abs=0.2)
    assert np.array_equal(torso.vertical_shift(torso_region(whole, 0.4)),
                          torso.vertical_shift(torso_region(whole[:, top:], 0.0)))


def test_readout_b_is_check_rr_s_unchanged():
    assert inspect.getsource(torso.vertical_shift) == inspect.getsource(check_rr.vertical_shift)
    assert inspect.getsource(torso.shift_rate) == inspect.getsource(check_rr.shift_rate)
    region = np.random.default_rng(3).normal(100.0, 20.0, (40, 18, 30))
    assert np.array_equal(torso.vertical_shift(region), check_rr.vertical_shift(region))
    dy = np.sin(2 * np.pi * 0.3 * np.arange(600) / 10.0)
    assert torso.shift_rate(dy, 10.0) == check_rr.shift_rate(dy, 10.0)


def test_the_hook_reaches_every_frame_and_changes_nothing_else(captured, video, landmarker,
                                                               frame_count):
    for name in ("still_avi", "fps60_avi"):  # stride 1, and stride 2 for heart rate
        clip, fps, quality_then = captured(name)
        stream = TorsoStream()
        clip_now, fps_now, quality_now = session.crops_from_video(video(name), landmarker,
                                                                  torso=stream)
        assert np.array_equal(clip_now, clip) and fps_now == fps
        assert same(dataclasses.asdict(quality_now), dataclasses.asdict(quality_then))
        assert stream.seen == frame_count(name)
        assert stream.box_ry1 == min(max(quality_now.box[3], 0.0), 1.0)


def test_each_gate_s_verdict_and_notes_are_recorded(captured):
    still = captured("still_avi")[2]
    assert still.gates == dict(framing="ACCEPT", face="ACCEPT", rate="ACCEPT", motion="ACCEPT")
    assert still.gate_notes == [] and len(still.box) == 4 and still.box[1] < still.box[3]
    low_rate = captured("fps24_avi")[2]
    assert low_rate.gates["rate"] == "WARN"
    assert ("rate", "WARN", low_rate.reasons[0]) in low_rate.gate_notes
    moving = captured("bob_avi")[2]
    assert moving.gates["motion"] == "REJECT" and moving.gates["framing"] == "ACCEPT"
    assert moving.reasons == [n for g, level, n in moving.gate_notes
                              if g == "motion" and level == "REJECT"]
    portrait = captured("portrait_bob_avi")[2]  # each gate keeps its own verdict, not the worst
    assert portrait.verdict == "REJECT"
    assert (portrait.gates["framing"], portrait.gates["motion"]) == ("WARN", "REJECT")
    missing = captured("three_missed_avi")[2]
    assert missing.gates["face"] == "REJECT"


# ----------------------------------------------------------------- the reading --

def test_a_breathing_torso_is_read(minute):
    reading = breathing_reading(minute, quality())
    assert (reading["status"], reading["value"], reading["reasons"]) == ("ok", 15, [])
    assert reading["rate_bpm"] == pytest.approx(BPM, abs=0.2)
    assert (reading["fs"], reading["block"], reading["seconds"]) == (10.0, 3, 60.0)
    assert (reading["rows"], reading["rows_share"]) == (72, 0.6)
    assert reading["agree"] is True and reading["b_rate_bpm"] == pytest.approx(BPM, abs=0.5)
    assert len(reading["trace"]) == 600 and max(abs(x) for x in reading["trace"]) == 1.0


def test_only_the_first_minute_is_read():
    stream = collected(seconds=70.0)
    assert stream.strip().shape == (600, 72, 160, 3) and stream.seen == 2100
    reading = breathing_reading(stream, quality())
    assert reading["status"] == "ok" and reading["seconds"] == 70.0


@pytest.mark.parametrize("scene, reason", [
    (dict(seconds=50.0), "the capture was too short for breathing"),
    (dict(fps=15.0), "the frame rate was too low for breathing"),
    (dict(box_ry1=0.925), "too little of the chest was in view below the face"),  # 9 of 120 rows
    (dict(amplitude_px=0.0), "no steady breathing rhythm was found"),
])
def test_breathing_s_own_refusals(scene, reason):
    reading = breathing_reading(collected(**scene), quality())
    assert (reading["status"], reading["value"]) == ("no_reading", None)
    assert len(reading["reasons"]) == 1 and reading["reasons"][0].startswith(reason)


def test_the_floor_is_eight_percent_of_the_height():
    assert MIN_TORSO_SHARE == 0.08
    refused = collected(box_ry1=0.925)  # 9 rows: 7.5%
    read = collected(box_ry1=0.9165)  # 10 rows: 8.3%
    assert (refused.rows, read.rows) == (9, 10)
    assert breathing_reading(refused, quality())["status"] == "no_reading"
    assert breathing_reading(read, quality())["value"] == 15


def test_the_face_checks_and_the_motion_gate_refuse_breathing(minute):
    face_note = ("the face moved out of the analysed area (at worst 30% of it inside); "
                 "keep still and centred")
    refused = breathing_reading(minute, quality({"face": "REJECT"}, [("face", "REJECT", face_note)]))
    assert (refused["status"], refused["value"], refused["reasons"]) == ("no_reading", None, [face_note])
    motion_note = ("the head moved 2.3 px per window in the crop (limit 1.7); "
                   "hold still during the capture")
    refused = breathing_reading(minute, quality({"motion": "REJECT"},
                                                [("motion", "REJECT", motion_note)]))
    assert refused["reasons"] == [motion_note] and refused["value"] is None


def test_a_face_warning_makes_breathing_indicative(minute):
    note = "a second face was in view in 12 of 12 sample frames; only one person should face the camera"
    reading = breathing_reading(minute, quality({"face": "WARN"}, [("face", "WARN", note)]))
    assert (reading["status"], reading["value"], reading["reasons"]) == ("indicative", 15, [note])


def test_heart_rate_s_own_gates_never_refuse_breathing(minute):
    notes = [("framing", "REJECT", "face box extends past the frame; sit further back"),
             ("rate", "WARN", "24.0 fps is below the 30 fps training rate; treat as indicative")]
    reading = breathing_reading(minute, quality({"framing": "REJECT", "rate": "WARN"}, notes))
    assert (reading["status"], reading["value"], reading["reasons"]) == ("ok", 15, [])


def test_a_weak_rhythm_is_indicative_and_the_cut_is_below(minute, monkeypatch):
    for share, status in ((INDICATIVE_SHARE - 0.01, "indicative"), (INDICATIVE_SHARE, "ok")):
        monkeypatch.setattr(torso, "torso_rate",
                            lambda frames, box_ry1, fs, share=share: TorsoReading(15.2, share, 0, 72))
        reading = breathing_reading(minute, quality())
        assert (reading["status"], reading["value"]) == (status, 15)
        assert (reading["reasons"][0].startswith("the breathing rhythm was weak")
                if status == "indicative" else reading["reasons"] == [])


# ------------------------------------------------------------------ end to end --

def test_a_landscape_capture_s_breathing_is_read_through_the_capture_path(tmp_path, landmarker):
    stream = TorsoStream()
    _, _, captured_quality = session.crops_from_video(_landscape_video(tmp_path / "landscape.avi"),
                                                      landmarker, torso=stream)
    # 20 fps is flagged for heart rate; breathing averages it to 10 fps and reads it.
    assert captured_quality.gates["rate"] == "WARN" and captured_quality.gates["face"] == "ACCEPT"
    reading = breathing_reading(stream, captured_quality)
    assert (reading["status"], reading["value"], reading["block"], reading["fs"]) == ("ok", 15, 2, 10.0)
    assert reading["rate_bpm"] == pytest.approx(BPM, abs=0.3)
    assert reading["rows_share"] >= MIN_TORSO_SHARE and reading["seconds"] == 60.0