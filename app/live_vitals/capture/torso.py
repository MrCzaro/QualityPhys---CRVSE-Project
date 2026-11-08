"""Respiratory rate in the app: the torso strip beside the face crop, and the reading taken
from it.

Research code behind a switch that is off by default. With breathing switched on,
`crops_from_video` hands every decoded frame to a `TorsoStream`, which keeps only the part
of the frame below the padded face box, reduced and averaged the way the development data
were; `breathing_reading` then applies the app's rules for breathing and readout A
(`signal.respiration.torso_rate`, unchanged). Not a medical device: the rate is a research
reading, with no clinical interpretation.

The stream:

- **Geometry.** Each frame is reduced with INTER_AREA so its shorter side is SHORT_SIDE_PX,
  aspect kept (640x480 becomes 160x120), and only the rows from ceil(box_ry1 x height) down
  are kept: the rows readout A reads. The subject's face never enters the stream.
- **Time.** Blocks of round(fps / BLOCK_RATE_HZ) consecutive decoded frames are averaged, as
  VitalVideos' frames_full averaged 6 frames at 60 fps and NB_P3_40's compression ladder 3
  at 30 fps, with check_rr.reduced_video's arithmetic: a float32 sum, rounded to 8 bits.
  Only the first READ_SECONDS are kept.

The reading:

- **Refused** when the face checks or the motion gate refused the capture; when the capture
  is shorter than MIN_SECONDS; when a block averages fewer than MIN_BLOCK frames or the
  averaged rate falls outside REDUCED_FS_RANGE; when less than MIN_TORSO_SHARE of the
  reduced frame's height lies below the face box; and when readout A finds no breathing
  rhythm. The heart-rate model's own gates - the frame-rate band, the frame aspect, the
  clamped box - and its window quality never refuse it: readout A reads where the pulse
  fails.
- **Indicative** when readout A's spectral concentration falls below INDICATIVE_SHARE, or
  when the face checks warned about the capture.
- **Readout B**, the torso's vertical shift, is copied unchanged from scripts/check_rr.py and
  reported beside A as a cross-check that decides nothing.

The constants live here and not in config.py: check_ubfc_regression certifies every
uppercase constant there against the heart-rate baselines, and none of these belongs to them.
"""
import cv2
import numpy as np

from ..signal.respiration import (breathing_band, components, peak_share, resp_rate,
                                  torso_rate, torso_region)

SHORT_SIDE_PX = 120  # the reduced frame's shorter side; frames_full is 120 px wide
BLOCK_RATE_HZ = 10.0  # the rate the averaging aims at, frames_full's
MIN_BLOCK = 2  # frames averaged per block, at least
REDUCED_FS_RANGE = (8.0, 13.0)  # the averaged rate a reading accepts
READ_SECONDS = 60.0  # one reading over the first minute, as developed
MIN_SECONDS = 55.0  # a shorter capture is not read
MIN_TORSO_SHARE = 0.08  # of the reduced height below the box; development's least was 0.076
# VV-240's lowest quintile of readout A's peak concentration, from NB_P3_40's freeze record:
# below it lay 10 of the development's 11 misses, and both of the held-out split's.
INDICATIVE_SHARE = 0.5611949695893644
AGREE_BPM = 2.0  # readouts A and B agree within this
SUBJECT_GATES = ("face", "motion")  # the capture gates whose refusal refuses breathing too


def reduced_size(width, height):
    """The (width, height) a frame is reduced to: its shorter side SHORT_SIDE_PX, aspect kept."""
    scale = SHORT_SIDE_PX / min(width, height)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def block_size(fps):
    """Frames averaged per block: the whole number bringing fps nearest BLOCK_RATE_HZ, or 0
    for a rate that cannot be used."""
    if not np.isfinite(fps) or fps <= 0:
        return 0
    return int(round(fps / BLOCK_RATE_HZ))


class TorsoStream:
    """Collects the reduced torso strip while `crops_from_video` decodes a capture.

    `begin` is called once the face box is known, before the first frame; `add` with every
    decoded frame, BGR as OpenCV decodes it. Each frame is reduced whole, so that INTER_AREA
    averages exactly the pixels it averaged in development, and only its rows below the box
    are kept and summed, block by block: the subject's face is never held. A last, partial
    block is dropped, as in check_rr.reduced_video.
    """

    def __init__(self):
        self.started = False
        self.size, self.top, self.box_ry1 = (0, 0), 0, float("nan")
        self.fps, self.block, self.limit = float("nan"), 0, 0
        self.seen, self.first_ms, self.last_ms = 0, None, None
        self._blocks, self._sum, self._count = [], None, 0

    def begin(self, box, width, height, fps):
        """Fixes the strip and the averaging from the capture's face box, frame size and
        delivered frame rate."""
        self.box_ry1 = float(min(max(box[3], 0.0), 1.0))
        self.size = reduced_size(width, height)
        self.top = int(np.ceil(self.box_ry1 * self.size[1]))  # as torso_region cuts it
        self.fps, self.block = float(fps), block_size(fps)
        # The frames read: whole blocks within the first READ_SECONDS.
        self.limit = int(READ_SECONDS * self.fps // self.block) * self.block if self.block else 0
        self.started = True

    def add(self, bgr, stamp_ms):
        """Takes the next decoded frame, BGR, with its timestamp in ms."""
        self.seen += 1
        if self.first_ms is None:
            self.first_ms = stamp_ms
        self.last_ms = stamp_ms
        if self.seen > self.limit or self.top >= self.size[1]:
            return
        small = cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA)[self.top:]
        small = small.astype(np.float32)
        self._sum = small if self._sum is None else self._sum + small
        self._count += 1
        if self._count == self.block:
            self._blocks.append(np.clip(np.rint(self._sum / self.block), 0, 255).astype(np.uint8))
            self._sum, self._count = None, 0

    @property
    def rows(self):
        """Rows of the reduced frame below the face box."""
        return max(self.size[1] - self.top, 0)

    @property
    def rows_share(self):
        """Those rows as a share of the reduced frame's height."""
        return self.rows / self.size[1] if self.size[1] else 0.0

    @property
    def reduced_fps(self):
        """The rate of the averaged blocks."""
        return self.fps / self.block if self.block else float("nan")

    @property
    def seconds(self):
        """The capture's length: its timestamps' span plus one frame, else frames over rate."""
        if not self.seen or not self.fps > 0:
            return 0.0
        if self.first_ms is not None and self.last_ms > self.first_ms:
            return (self.last_ms - self.first_ms) / 1000.0 + 1.0 / self.fps
        return self.seen / self.fps

    def strip(self):
        """The averaged blocks as [T, rows, width, 3] uint8, RGB."""
        if not self._blocks:
            return np.zeros((0, self.rows, self.size[0], 3), dtype=np.uint8)
        # The frames were reduced as decoded, BGR; INTER_AREA averages each channel on its
        # own, so reversing the channels now equals converting each frame first.
        return np.ascontiguousarray(np.asarray(self._blocks)[..., ::-1])


# Readout B, copied unchanged from scripts/check_rr.py; a test holds the two copies equal.

def vertical_shift(region):
    """Each frame's vertical offset from the recording's mean region, in pixels: Hann-weighted
    cross-correlation, its peak refined by a parabola through the neighbouring rows."""
    n, h, w = region.shape
    weight = np.outer(np.hanning(h), np.hanning(w))
    mean_region = region.mean(axis=0)
    reference = np.conj(np.fft.rfft2((mean_region - mean_region.mean()) * weight))
    dy = np.zeros(n)
    for i in range(n):
        frame = region[i]
        corr = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2((frame - frame.mean()) * weight) * reference,
                                             s=(h, w)))
        iy, ix = np.unravel_index(int(corr.argmax()), corr.shape)
        iy, ix = min(max(iy, 1), h - 2), min(max(ix, 1), w - 2)
        left, centre, right = corr[iy - 1, ix], corr[iy, ix], corr[iy + 1, ix]
        curvature = left - 2.0 * centre + right
        offset = 0.5 * (left - right) / curvature if abs(curvature) > 1e-12 else 0.0
        dy[i] = iy - h // 2 + (offset if abs(offset) <= 0.5 else 0.0)
    return dy


def shift_rate(dy, fs):
    """Readout B: (rate, share) of the vertical shift's breathing-band series."""
    series = breathing_band(dy, fs)
    return resp_rate(series, fs), peak_share(series, fs)


def _finite(value, digits):
    """A float rounded for the page, or None when it is not finite."""
    return round(float(value), digits) if np.isfinite(value) else None


def breathing_reading(stream, quality):
    """The breathing reading for one capture, as a dict ready for JSON.

    `status` is "ok", "indicative" or "no_reading"; `reasons` says why a reading was refused
    or qualified; `value` is the rate in whole breaths/min, or None. The rest describes the
    reading for Diagnostics: readout A's rate, concentration and component, the strip's rows,
    the averaged rate, the seconds read, readout B and whether the two agree, and the chosen
    component's trace, scaled to a largest magnitude of 1.
    """
    out = dict(vital="respiratory_rate", unit="br/min", value=None, status="no_reading",
               reasons=[], rate_bpm=None, share=None, component=None, rows=stream.rows,
               rows_share=round(stream.rows_share, 3), fs=_finite(stream.reduced_fps, 2),
               block=stream.block, seconds=round(stream.seconds, 1), b_rate_bpm=None,
               b_share=None, agree=None, trace=[])

    def refused(*reasons):
        out["reasons"] = [reason for reason in reasons if reason]
        return out

    gate_notes = getattr(quality, "gate_notes", None) or []
    gates = getattr(quality, "gates", None) or {}
    for gate in SUBJECT_GATES:
        if gates.get(gate) == "REJECT":
            return refused(*(note for name, level, note in gate_notes
                             if name == gate and level == "REJECT"))
    if not stream.started:
        return refused("the breathing stream was not collected")
    if stream.seconds < MIN_SECONDS:
        return refused(f"the capture was too short for breathing ({stream.seconds:.0f} s; "
                       f"it needs {MIN_SECONDS:.0f} s)")
    low, high = REDUCED_FS_RANGE
    if stream.block < MIN_BLOCK or not low <= stream.reduced_fps <= high:
        return refused(f"the frame rate was too low for breathing ({stream.fps:.1f} fps)")
    if stream.rows_share < MIN_TORSO_SHARE:
        return refused("too little of the chest was in view below the face; sit further back")

    strip = stream.strip()
    reading = torso_rate(strip, 0.0, stream.reduced_fps)
    if not np.isfinite(reading.rate_bpm):
        return refused("no steady breathing rhythm was found between 6 and 42 breaths/min")

    reasons = []
    if reading.share < INDICATIVE_SHARE:
        reasons.append(f"the breathing rhythm was weak (concentration {reading.share:.2f}); "
                       f"treat as indicative")
    reasons += [note for name, level, note in gate_notes if name == "face" and level == "WARN"]

    region = torso_region(strip, 0.0)
    b_rate, b_share = shift_rate(vertical_shift(region), stream.reduced_fps)
    trace = components(region, stream.reduced_fps)[reading.component]
    trace = trace / (np.abs(trace).max() or 1.0)
    out.update(value=int(np.floor(reading.rate_bpm + 0.5)),
               status="indicative" if reasons else "ok", reasons=reasons,
               rate_bpm=round(reading.rate_bpm, 2), share=round(reading.share, 3),
               component=int(reading.component), b_rate_bpm=_finite(b_rate, 2),
               b_share=_finite(b_share, 3),
               agree=(bool(abs(reading.rate_bpm - b_rate) <= AGREE_BPM)
                      if np.isfinite(b_rate) else None),
               trace=[round(float(x), 4) for x in trace])
    return out