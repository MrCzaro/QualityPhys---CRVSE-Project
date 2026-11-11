"""FastHTML server for the CRVSE live_vitals research demo.

The browser captures a clip and uploads it once; this server runs the same
`crops_from_video` path the CLI and the validation scripts use, so preprocessing
parity with the training notebooks is structural rather than reimplemented.

Uploaded video is written to a temporary file, analysed, and deleted in a
`finally` block; a copy left behind by a server stopped mid-analysis is deleted by
a later start. No frame, crop or clip is ever persisted.

Run:
    python -m app.live_vitals.web.app             # this machine only, plain HTTP
    python -m app.live_vitals.web.app --https     # on the LAN, for phone testing
    python -m app.live_vitals.web.app --rr        # with the experimental breathing tile
    python -m app.live_vitals.web.app --debug     # a capture report in this terminal
"""
import argparse
import json
import logging
import sys
import tempfile
import threading
import socket
import time
from pathlib import Path

import numpy as np
import cv2
from fasthtml.common import *
from monsterui.all import *
import fasthtml.common as fh
from starlette.datastructures import UploadFile
from starlette.responses import JSONResponse
from starlette.staticfiles import StaticFiles

_REPO_ROOT = Path(__file__).resolve().parents[3]
# Run as a file (python app.py), Python puts this folder first on sys.path, and this
# file - named app.py - then shadows the repository's `app` package, which has no
# __init__.py: "'app' is not a package". Taking the folder off the path lets both
# launches work; run as a module (-m), it was never on it.
_HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _HERE]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
    
from app.live_vitals import config
from app.live_vitals.capture.session import (crops_from_video, framing_verdict, second_faces,
                                             stable_box, worst_verdict)
from app.live_vitals.capture.torso import MIN_TORSO_SHARE, TorsoStream, breathing_reading
from app.live_vitals.estimators import registry
from app.live_vitals.preprocess.face_box import make_landmarker

CERT_DIR = _REPO_ROOT / "app" / "live_hr_demo" / "certs"
DISCLAIMER = ("Research demo, not a medical device. Not validated for diagnosis "
              "or treatment decisions.")
SPECTRAL_NAME = "hr_spectral"
# Respiratory rate (capture/torso.py) is research code behind a switch that is off by
# default: without --rr the page, its requests and every payload are as they were before.
# main() sets the switches (parse_args); importing this module reads none.
RR_ENABLED = False
DEBUG_REPORT = config.DEBUG_REPORT
# FastHTML runs a sync handler in a threadpool and awaits an async one on the event
# loop, so the handlers that do real work are sync: as async ones they held up every
# other request until a capture's analysis finished. MediaPipe detectors are not safe
# to call concurrently, so one shared detector is guarded by a lock. Loading a
# checkpoint costs a few hundred milliseconds, so estimators are cached too.
_LANDMARKER = None
_LANDMARKER_LOCK = threading.Lock()
_ESTIMATORS = {}


def landmarker():
    """Returns the shared MediaPipe landmarker, creating it on first use."""
    global _LANDMARKER
    if _LANDMARKER is None:
        _LANDMARKER = make_landmarker()
    return _LANDMARKER


def installed(name):
    """Whether a registered estimator's weights are present; the classical one has none."""
    return registry.get_estimator(name).is_available()


def estimator(name):
    """Returns a cached estimator instance by registered name."""
    if name not in _ESTIMATORS:
        _ESTIMATORS[name] = registry.get_estimator(name)
    return _ESTIMATORS[name]


def quality_payload(quality):
    """Serialises capture diagnostics for the browser."""
    return dict(width=quality.width, height=quality.height,
                # Both rates: the one the frames were delivered at, and the one
                # the container claimed. A gap between them is the note above.
                effective_fps=(round(float(quality.effective_fps), 2)
                               if np.isfinite(quality.effective_fps) else None),
                declared_fps=(round(float(quality.source_fps), 2)
                              if np.isfinite(quality.source_fps) else None),
                n_frames=quality.n_frames,
                detections=quality.detections,
                detections_attempted=quality.detections_attempted,
                verdict=quality.verdict,
                crop_aspect=round(quality.crop_aspect, 3),
                frac_side_lost=round(quality.frac_side_lost, 3),
                # Head motion in the crop, as the motion gate measured it; None when the
                # clip was too short to judge.
                motion_px=(round(float(quality.motion_px), 2)
                           if np.isfinite(quality.motion_px) else None),
                motion_periodic=(round(float(quality.motion_periodic), 2)
                                 if np.isfinite(quality.motion_periodic) else None),
                # The face checks: samples with a second face, and the smallest share of
                # the face inside the held box (None when not judged).
                second_face_samples=quality.second_face_samples,
                face_inside_min=(round(float(quality.face_inside_min), 3)
                                 if np.isfinite(quality.face_inside_min) else None),
                notes=list(quality.notes),
                # The notes behind the verdict, which the page gives as the reason for a
                # refusal or a qualified reading; the rest stay in Diagnostics.
                reasons=list(quality.reasons))


def lan_address():
    """Returns this machine's LAN address, for reaching the server from a phone."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Selects a route without sending anything, which reveals the local
        # address of the interface that would carry outbound traffic.
        probe.connect(("8.8.8.8", 80))
        return probe.getsockname()[0]
    except Exception:
        return None
    finally:
        probe.close()


def announce(scheme, port, lan=True):
    """Prints the URLs the server can be reached on; the LAN one only when it listens there."""
    print(f"\nLink: {scheme}://localhost:{port}")
    address = lan_address() if lan else None
    if address:
        print(f"LAN : {scheme}://{address}:{port}   (for phone testing)\n")

app, rt = fast_app(
    hdrs=(*Theme.blue.headers(apex_charts=True),
          Link(rel="icon", type="image/x-icon", href="/static/favicon.ico")),
    live=False, static_path=str(Path(__file__).parent))



# FastHTML's catch-all static route answers /{fname}.{ext} with the file at
# f"{static_path}/{fname}.{ext}" and never checks that the path stays inside
# static_path, so /../ (or %2e%2e%2f) reached any csv, video or yaml on the drive -
# datasets included (FastHTML 0.14.3, still in 0.14.13). The page needs only
# web/static, so the route is dropped and that one folder is mounted through
# Starlette's StaticFiles, which refuses any path that leaves it.
app.router.routes = [r for r in app.router.routes
                     if "{fname:path}" not in getattr(r, "path", "")]
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
# Request bodies past these sizes are refused before they are read. A 60 s capture at
# the page's 6 Mbit/s is about 45 MB and a framing frame a JPEG of tens of kilobytes.
# No other route takes a body, but FastHTML reads any body that is not a form into
# memory whatever the route, so every route has a limit.
MB = 1024 * 1024
UPLOAD_LIMITS = {"/api/analyze": 150 * MB, "/api/framing": 5 * MB}
OTHER_BODY_LIMIT = 1 * MB
# A capture costs memory in proportion to its length, about 16 kB per frame once
# cropped, and a still scene compresses to almost nothing: the size limit alone does
# not bound it. Ten minutes at 30 fps, five at 60.
MAX_CAPTURE_FRAMES = 18_000
# Uploads are copied to files named with this prefix, so a later start can find what a
# stopped one left behind without touching anything else in the temporary folder.
CAPTURE_PREFIX = "live_vitals_capture_"
STALE_CAPTURE_SECONDS = 15 * 60
log = logging.getLogger("live_vitals.web")


class BodyTooLarge(Exception):
    """A request body passed its route's limit while it was being read."""


class BodyLimit:
    """ASGI middleware that refuses a request body over its route's limit.

    A body that declares its length is refused before any of it is read; one sent in
    chunks is counted as it arrives and refused at the limit. Either way the reply is
    the JSON the page renders, with status 413, and the connection is closed.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = UPLOAD_LIMITS.get(scope["path"], OTHER_BODY_LIMIT)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            return await refuse(scope, receive, send, limit, int(declared))
        received, started = 0, False

        async def counted():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise BodyTooLarge
            return message

        async def tracked(message):
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, counted, tracked)
        except BodyTooLarge:
            if started:
                raise
            await refuse(scope, receive, send, limit, None)


async def refuse(scope, receive, send, limit, size):
    """Sends the 413 reply, and logs what was refused and from where."""
    client = (scope.get("client") or ("an unknown client",))[0]
    body = "a body sent in chunks" if size is None else f"a body of {size / MB:.1f} MB"
    log.warning("refused %s to %s from %s: the limit is %.0f MB",
                body, scope["path"], client, limit / MB)
    reply = JSONResponse(dict(ok=False, message=f"the upload is over the {limit / MB:.0f} MB limit"),
                         status_code=413, headers={"Connection": "close"})
    await reply(scope, receive, send)


app.add_middleware(BodyLimit)


def sweep_stale_captures(folder=None, older_than_s=STALE_CAPTURE_SECONDS):
    """Deletes capture files an earlier run left behind, and returns how many.

    Every capture is deleted when its request ends, but a server stopped mid-analysis
    (a crash, a closed terminal, a power cut) leaves its copy in the temporary folder.
    Only this app's files are touched, and only once they are old enough that no
    analysis in another running instance can still be reading them.
    """
    folder = Path(folder or tempfile.gettempdir())
    cutoff = time.time() - older_than_s
    removed = 0
    for path in folder.glob(f"{CAPTURE_PREFIX}*"):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError:
            pass  # gone already, or still open in another process
    return removed
# These are deliberately MonsterUI/Tailwind utility classes, not a second CSS
# system.  They make the dashboard feel like one clinical instrument in both
# the light and dark variants that Theme.blue supplies.
PANEL = (CardT.default, "rounded-2xl border border-border shadow-sm")

def chip(chip_id, text="—", tone=LabelT.secondary):
    """Renders a status pill that the client recolours in place."""
    return Label(text, id=chip_id, cls=tone)


def card_heading(title, subtitle, chip_element):
    """Card header: stacked title and subtitle on the left, a status pill right.

    A plain Div is used rather than DivVStacked because the latter centres its
    children, and a centred title reads as misaligned beside a left-aligned body.
    """
    return DivFullySpaced(
        Div(CardTitle(title), Subtitle(subtitle)),
        chip_element)


def vital_tile(title, value_id, unit, footnote, icon, chip_element=None):
    """A vitals tile: title and status on top, a large value, a muted footnote.

    The value starts muted; the client clears that class when a real reading
    arrives, so an empty tile never reads as a rendering fault.
    """
    return Card(
        DivFullySpaced(
            DivLAligned(
                Div(UkIcon(icon, cls="h-5 w-5"),
                    cls="rounded-xl bg-primary/10 p-2 text-primary"),
                H4(title, cls="text-base font-semibold"),
                cls="space-x-3"),
            chip_element or Label("pending", cls=LabelT.secondary)),
        DivLAligned(
            Span("—", id=value_id,
                 cls="text-5xl font-semibold tracking-tight tabular-nums text-muted-foreground"),
            Span(unit, cls=TextPresets.muted_sm),
            cls="items-baseline space-x-2"),
        P(footnote, id=f"{value_id}-note", cls=(TextPresets.muted_sm, "pt-1")),
        cls=PANEL)


def confidence(prefix):
    """A confidence bar with a numeric caption, driven by the client."""
    return Div(
        DivFullySpaced(P("confidence", cls=TextPresets.muted_sm),
                       P("—", id=f"{prefix}-conf-text", cls=TextPresets.muted_sm)),
        Progress(value="0", max="100", id=f"{prefix}-conf", cls="w-full"),
        cls="pt-2 space-y-1")

def cross_check_payload(result):
    """Serialises the spectral cross-check, or None when it was not run."""
    if result is None:
        return None
    detail = result.detail or {}
    value = None if result.value != result.value else round(float(result.value), 2)
    # Each method keeps its own window count. A method that agrees while surviving
    # five windows is not the same evidence as one that agrees over sixty, and the
    # bare number hides that difference.
    methods = {name: dict(hr=(None if row["hr_bpm"] != row["hr_bpm"]
                              else round(float(row["hr_bpm"]), 2)),
                          status=row.get("status"),
                          n_windows=row.get("n_windows"),
                          n_total=row.get("n_total"))
               for name, row in (detail.get("method_hr") or {}).items()}
    return dict(value=value, unit=result.unit, status=result.status,
                confidence=round(float(result.confidence), 3),
                method=detail.get("method"), method_hr=methods,
                n_windows=detail.get("n_windows"), n_total=detail.get("n_total"))


def print_capture_report(payload, client_raw=None):
    """Prints the diagnostics panel to the server terminal, for device testing.

    A phone can display the panel but not hand it back; this puts the same
    numbers where they can be copied. The client block is the part the panel
    cannot show: which MIME type MediaRecorder actually chose, and what the
    browser granted for the camera against what was asked for.
    """
    quality = payload.get("quality") or {}
    line = "=" * 74
    print(f"\n{line}\ncapture report   model={payload.get('model')}")

    if client_raw:
        try:
            client = json.loads(client_raw)
        except (ValueError, TypeError):
            client = {"raw": str(client_raw)[:200]}
        want = client.get("requested") or {}
        print(f"  client     {str(client.get('ua', ''))[:96]}")
        print(f"             mime={client.get('mime') or 'browser default'}   "
              f"granted {client.get('width')}x{client.get('height')}"
              f"@{client.get('frameRate')}   "
              f"requested {want.get('width')}x{want.get('height')}@{want.get('fps')}")

    notes = quality.get("notes") or []
    print(f"  capture    {quality.get('width')}x{quality.get('height')}  "
          f"{quality.get('effective_fps')} fps "
          f"(declared {quality.get('declared_fps')})  "
          f"{quality.get('n_frames')} frames  "
          f"verdict={quality.get('verdict')}  aspect={quality.get('crop_aspect')}  "
          f"side_lost={quality.get('frac_side_lost')}")
    print(f"             detections {quality.get('detections')}"
          f"/{quality.get('detections_attempted')}"
          + (f"   notes: {'; '.join(notes)}" if notes else ""))

    value = payload.get("value")
    print(f"  reading    {'refused' if value is None else str(value) + ' ' + str(payload.get('unit'))}"
          f"   status={payload.get('status')}   confidence={payload.get('confidence')}")
    print(f"  gates      windows {payload.get('n_windows')}/{payload.get('n_total')}   "
          f"usable={payload.get('usable_fraction')}   "
          f"no_peak={payload.get('n_no_peak')}   spread={payload.get('spread_bpm')}")

    breathing = payload.get("breathing")
    if breathing:
        value = "refused" if breathing["value"] is None else f"{breathing['value']} br/min"
        print(f"  breathing  {value}   status={breathing['status']}   "
              f"A={breathing['rate_bpm']} conc={breathing['share']}   "
              f"rows={breathing['rows']} ({breathing['rows_share']})   fs={breathing['fs']}   "
              f"B={breathing['b_rate_bpm']} agree={breathing['agree']}")
        for reason in breathing["reasons"]:
            print(f"             - {reason}")

    spectral = payload.get("spectral")
    if spectral:
        parts = []
        for name, m in (spectral.get("method_hr") or {}).items():
            hr = m.get("status") or "none" if m.get("hr") is None else f"{m['hr']}"
            parts.append(f"{name} {hr} ({m.get('n_windows')}/{m.get('n_total')})")
        methods = spectral.get("method_hr") or {}
        pos, chrom = methods.get("pos"), methods.get("chrom")
        spread = (abs(pos["hr"] - chrom["hr"])
                  if pos and chrom and pos.get("hr") is not None and chrom.get("hr") is not None
                  else None)
        print(f"  spectral   {'   '.join(parts)}"
              + (f"   pos-chrom gap {spread:.2f} bpm" if spread is not None else ""))

    hrs = payload.get("window_hr") or []
    if hrs:
        confs = payload.get("window_confidence") or []
        kept = payload.get("window_kept") or []
        cells = [f"{i}:{hr:.1f}/{confs[i]:.2f}{'' if kept[i] else '*'}"
                 for i, hr in enumerate(hrs)]
        # A 3-minute recording produces 65 windows; one line would be unreadable.
        for row in range(0, len(cells), 6):
            label = "  windows  " if row == 0 else "           "
            print(label + "  " + "  ".join(f"{c:>14}" for c in cells[row:row + 6]))
        print("             (* = dropped by the gates)")
    print(f"{line}\n", flush=True)




@rt("/api/models")
def api_models():
    """Lists registered estimators and whether their weights are present."""
    models = []
    for name in registry.available():
        est = registry.get_estimator(name)
        models.append(dict(name=name, vital=est.vital, unit=est.unit,
                           available=est.is_available(),
                           default=(name == registry.DEFAULT_ESTIMATOR)))
    return dict(models=models)


# The last framing failure logged. The page asks once a second, so a failure is
# logged when it begins, not every second it lasts; a check that succeeds ends it.
_FRAMING_FAILURE = None


@rt("/api/framing", methods=["POST"])
def api_framing(frame: UploadFile):
    """Classifies framing from a single preview frame.

    Used for live guidance before a capture starts. The frame is decoded in
    memory and discarded; nothing is written to disk.
    """
    global _FRAMING_FAILURE
    try:
        raw = np.frombuffer(frame.file.read(), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            return dict(ok=False, message="could not decode frame")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]

        with _LANDMARKER_LOCK:
            box, detections, faces = stable_box([rgb], landmarker())
        if box is None:
            result = dict(ok=True, verdict="NO_FACE", width=width, height=height,
                          notes=["no face detected"])
        else:
            verdict, report, notes = framing_verdict(box, width, height)
            # Said here as well as after the capture, so it can be put right before
            # recording. One frame cannot show a missed or drifting face.
            if second_faces(faces):
                verdict = worst_verdict(verdict, "WARN")
                notes = notes + ["a second face is in view; only one person should face "
                                 "the camera"]
            result = dict(ok=True, verdict=verdict, width=width, height=height,
                          crop_aspect=round(report["expected_aspect"], 3),
                          frac_side_lost=round(report["frac_side_lost"], 3),
                          box=[round(v, 4) for v in box], notes=notes)
            if RR_ENABLED:
                # The share of the reduced frame a capture would keep below this box for
                # breathing, worked out by the capture's own stream (the rate is unused).
                stream = TorsoStream()
                stream.begin(box, width, height, 30.0)
                result.update(torso_share=round(stream.rows_share, 3),
                              chest_in_view=bool(stream.rows_share >= MIN_TORSO_SHARE))
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        if message != _FRAMING_FAILURE:
            log.exception("framing check failed")
            _FRAMING_FAILURE = message
        return dict(ok=False, message=message)
    _FRAMING_FAILURE = None
    return result


@rt("/api/analyze", methods=["POST"])
def api_analyze(video: UploadFile, model: str = None, client: str = None):
    """Analyses one uploaded capture and returns a vital-sign reading.

    The upload is copied to a temporary file only because video decoding needs a
    path. The copy is deleted before this returns, whatever the outcome, and the
    upload's own spooled copy is closed as soon as it has been copied. A failure is
    logged here with its traceback and returned to the page as one line.
    """
    name = model or registry.DEFAULT_ESTIMATOR
    if name not in registry.available():
        return dict(ok=False, message=f"unknown model {name!r}")
    if not installed(name):
        return dict(ok=False, message=f"model {name!r} has no weights installed")

    suffix = Path(video.filename or "capture.mp4").suffix or ".mp4"
    handle = tempfile.NamedTemporaryFile(prefix=CAPTURE_PREFIX, suffix=suffix, delete=False)
    temp_path = Path(handle.name)
    size = 0
    try:
        # A piece at a time: read in one go, the capture would sit in memory as well.
        while chunk := video.file.read(MB):
            handle.write(chunk)
            size += len(chunk)
        handle.close()
        video.file.close()

        torso = TorsoStream() if RR_ENABLED else None
        try:
            with _LANDMARKER_LOCK:
                clip, fps, quality = crops_from_video(temp_path, landmarker(),
                                                      max_frames=MAX_CAPTURE_FRAMES,
                                                      torso=torso)
        except RuntimeError as exc:
            # A capture with no face in it is a refusal, not an error; anything else is.
            if not str(exc).startswith("no face detected"):
                raise
            return dict(ok=True, model=name, quality=None, status="no_face", value=None,
                        disclaimer=DISCLAIMER)

        payload = dict(ok=True, model=name, quality=quality_payload(quality),
                       disclaimer=DISCLAIMER)
        if torso is not None:
            # Breathing keeps its own gates (capture/torso.py): it is read before, and
            # whatever the outcome of, the heart-rate gates below.
            payload["breathing"] = breathing_reading(torso, quality)

        if quality.verdict == "REJECT":
            payload.update(status="capture_rejected", value=None)
            return payload
        if len(clip) < config.CLIP_LEN:
            payload.update(status="insufficient_frames", value=None,
                           message=f"{len(clip)} frames, need {config.CLIP_LEN}")
            return payload

        result = estimator(name).estimate(clip, fps)
        detail = result.detail or {}

        # The classical estimator shares no weights and no training data with a
        # neural one, so agreement between them is evidence that the model is not
        # simply confirming itself. It is not proof: both read the same video, and on
        # UBFC-Phys T1 they agreed while both being wrong in 7.4% of windows. When it
        # is the selected model it is reported as its own cross-check, which surfaces
        # the POS/CHROM/GREEN spread.
        if name == SPECTRAL_NAME:
            cross = result
        elif SPECTRAL_NAME in registry.available():
            cross = estimator(SPECTRAL_NAME).estimate(clip, fps)
        else:
            cross = None

        value = None if result.value != result.value else round(float(result.value), 2)
        payload.update(
            vital=result.vital, unit=result.unit, value=value,
            confidence=round(float(result.confidence), 3), status=result.status,
            n_windows=detail.get("n_windows"), n_total=detail.get("n_total"),
            usable_fraction=round(float(detail.get("usable_fraction", 0.0)), 3),
            spread_bpm=(round(float(detail["spread_bpm"]), 2)
                        if "spread_bpm" in detail else None),
            window_hr=[round(float(x), 2) for x in detail.get("window_hr", [])],
            window_confidence=[round(float(x), 3)
                               for x in detail.get("window_confidence", [])],
            window_kept=list(detail.get("window_kept", [])),
            window_start=[int(s) for s in detail.get("window_start", [])],
            n_no_peak=detail.get("n_no_peak", 0),
            clip_len=config.CLIP_LEN, window_stride=config.WINDOW_STRIDE,
            spectral=cross_check_payload(cross),
            waveform=([round(float(x), 4) for x in result.waveform]
                      if result.waveform is not None else []))
        if DEBUG_REPORT:
            print_capture_report(payload, client)
        return payload
    except Exception as exc:
        log.exception("analysis failed (model %s, %.1f MB %s upload)", name, size / MB, suffix)
        # The temporary file's path names this machine's user folder, which the page
        # has no use for.
        message = str(exc).replace(str(temp_path), "the capture")
        return dict(ok=False, message=f"{type(exc).__name__}: {message}")
    finally:
        # The capture never outlives the request: it is deleted here whatever happened
        # above or, if something still holds it open, by a later start.
        try:
            handle.close()
        except Exception:
            pass
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            log.exception("could not delete the capture %s", temp_path)


@rt("/")
def index():
    """Main capture and results view, with a collapsible diagnostics panel."""
    options = [
        fh.Option(name, value=name, selected=(name == registry.DEFAULT_ESTIMATOR))
        for name in registry.available() if installed(name)]

    # Only what the app measures is shown: variability could not be recovered from these
    # captures. Respiratory rate is research code behind the --rr switch, off by default,
    # and its tile is shown only when the switch is on.
    vitals = vital_tile("Heart rate", "model-hr", "bpm", "awaiting capture",
                        "heart-pulse", chip("model-status", "idle"))
    if RR_ENABLED:
        vitals = Grid(vitals,
                      vital_tile("Respiratory rate", "model-rr", "br/min",
                                 "experimental · torso motion · seated and still", "wind",
                                 chip("rr-status", "idle")),
                      cols_md=2, cols_sm=1, cls="gap-6")

    capture = Card(
        # The canvas carries the same mirroring as the video, so the overlay can be
        # drawn straight in frame coordinates without flipping them by hand.
        Div(Video(id="preview", playsinline=True, muted=True, autoplay=True,
                  cls="w-full rounded-xl border border-border bg-black block",
                  style="transform:scaleX(-1)"),
            Canvas(id="roi",
                   cls="absolute inset-0 w-full h-full pointer-events-none",
                   style="transform:scaleX(-1)"),
            # Everything below the video is off-screen on a phone, so each stage
            # of a capture has to be announced on the camera view itself. The
            # recording HUD is deliberately separate and unbacked: the subject
            # must still be able to see their own framing while it runs.
            Div(Div("", id="stage-big",
                    cls="text-7xl font-bold tabular-nums leading-none"),
                P("", id="stage-msg", cls="pt-3 text-sm opacity-90"),
                id="stage", style="display:none",
                cls="absolute inset-0 flex flex-col items-center justify-center "
                    "rounded-xl bg-black/60 text-center text-white "
                    "pointer-events-none"),
            Div(Span("", id="rec-pill",
                     cls="absolute right-2 top-2 rounded-full bg-red-600 px-3 "
                         "py-1 text-xs font-semibold tabular-nums text-white"),
                Div(Div(id="rec-fill",
                        cls="h-full w-0 rounded-full bg-red-500 transition-all"),
                    cls="absolute bottom-2 left-2 right-2 h-1.5 rounded-full "
                        "bg-white/30"),
                id="rec-hud", style="display:none",
                cls="absolute inset-0 pointer-events-none"),
            cls="relative"),
        # The spectral region is stated rather than drawn. Both boxes moved together,
        # so an inner rectangle told the viewer nothing they could act on while
        # sitting over their own eyes. The fraction is read from config so the text
        # cannot drift away from what the estimator actually averages.
        P("The box is the crop both estimators receive, estimated here from a "
          "single preview frame — the one used for the measurement is a median "
          "across the whole capture, frozen for its duration. The model reads the "
          "entire crop; the classical estimator averages only its central "
          f"{config.SPECTRAL_ROI_FRACTION:.0%}.", cls=TextPresets.muted_sm),
        P("The shaded band below the box is read for breathing. The area below the face "
          "(shoulders and upper chest) is also analysed, for breathing, in memory only; "
          "the breathing stream holds no face.", cls=TextPresets.muted_sm)
        if RR_ENABLED else None,
        Div(
            # The chips wrap as a row, and below 640 px the model menu takes a line of its
            # own: beside the chips at 390 px it squeezed them onto two or three lines
            # and cut its own label short. A long framing note still wraps in its chip.
            Div(Div(chip("framing-chip", "no camera"),
                    chip("chest-chip", "chest not checked") if RR_ENABLED else None,
                    P("", id="fps-chip", cls=TextPresets.muted_sm),
                    cls="flex flex-wrap items-center gap-x-3 gap-y-2"),
                Div(fh.Select(*options, id="model", cls="uk-select"), cls="w-full sm:w-56"),
                cls="flex flex-wrap items-center justify-between gap-3"),
            Div(
                Button(UkIcon("video", cls="mr-2 h-4 w-4"), "Start camera",
                       id="start", type="button",
                       cls=(ButtonT.primary, ButtonT.lg,
                            "flex-1 rounded-full px-5 font-semibold whitespace-nowrap")),
                Button(UkIcon("circle", cls="mr-2 h-3.5 w-3.5"), "Capture 60 s",
                       id="record", type="button", disabled=True,
                       cls=(ButtonT.default, ButtonT.lg,
                            "flex-1 rounded-full border border-primary/60 px-5 text-primary "
                            "font-semibold whitespace-nowrap disabled:opacity-60")),
                cls="flex items-center gap-2"),
            cls="space-y-3 border-t border-border pt-4"),
        P("Press start, wait for the framing chip to read ACCEPT, then capture.",
          id="state", cls=(TextPresets.muted_sm, "pt-1")),
        header=card_heading(
            "Camera capture",
            "face a window or lamp — not with one behind you",
            chip("privacy-chip", "analysed, never stored", LabelT.primary)),
        cls=(*PANEL, "col-span-4"))

    detail = Card(
        Div(confidence("model"),
            DividerLine(),
            DivFullySpaced(P("windows used", cls=TextPresets.muted_sm),
                           P("—", id="stat-windows", cls=(TextT.sm, "tabular-nums"))),
            DivFullySpaced(P("spread", cls=TextPresets.muted_sm),
                           P("—", id="stat-spread", cls=(TextT.sm, "tabular-nums"))),
            DivFullySpaced(P("capture rate", cls=TextPresets.muted_sm),
                           P("—", id="stat-rate", cls=(TextT.sm, "tabular-nums"))),
            DivFullySpaced(P("breathing cross-check", cls=TextPresets.muted_sm),
                           P("—", id="stat-rr-b", cls=(TextT.sm, "tabular-nums")))
            if RR_ENABLED else None,
            cls="space-y-3 rounded-xl bg-muted/30 p-4"),
        DividerLine(),
        DivFullySpaced(Div(Strong("Spectral", cls=TextT.sm),
                           P("classical cross-check", cls=TextPresets.muted_sm)),
                       chip("spec-status", "idle")),
        DivLAligned(Span("—", id="spec-hr",
                         cls="text-2xl tabular-nums text-muted-foreground"),
                    Span("bpm", cls=TextPresets.muted_sm),
                    cls="items-baseline space-x-2"),
        header=card_heading("Measurement quality", "how far to trust this reading",
                            chip("quality-chip", "idle")),
        cls=(*PANEL, "col-span-3"))

    # Every panel the client fills carries a placeholder, so an app that has not
    # measured anything yet reads as waiting rather than as broken.
    waiting = lambda: P("No capture yet.", cls=TextPresets.muted_sm)

    trend = Card(
        Div(waiting(), id="trend", cls="w-full"),
        P("Per-window heart rate. Hollow points were discarded by the quality "
          "gates; the dashed line is the reported median.",
          cls=TextPresets.muted_sm),
        header=card_heading("Trend", "stability across the capture",
                            chip("trend-chip", "idle")),
        cls=PANEL)

    diagnostics = Card(
        Grid(Div(H4("Capture quality"),
                 Div(waiting(), id="diag-quality", cls="font-mono text-xs pt-1")),
             Div(H4("Gates"),
                 Div(waiting(), id="diag-gates", cls="font-mono text-xs pt-1")),
             cols_md=2, cols_sm=1, cls="gap-8"),
        DividerLine(),
        H4("Windows"),
        Div(waiting(), id="diag-windows", cls="overflow-x-auto pt-1"),
        DividerLine(),
        H4("Spectral cross-check"),
        P("POS and CHROM read the same colour trace through different projections. "
          "Their diverging says the cross-check should not be trusted on this "
          "capture, however close either one lands to the model; their agreeing "
          "does not show that a pulse is present, since both can lock onto the "
          "same wrong component. GREEN carries no specular rejection and is shown "
          "for reference only.", cls=TextPresets.muted_sm),
        Div(waiting(), id="diag-spectral", cls="overflow-x-auto pt-1"),
        DividerLine(),
        H4("Reconstructed BVP waveform"),
        P("Drawn on the capture's own timeline at about 100 px per second, so "
          "individual beats are legible — scroll sideways to read the whole strip. "
          "Analysis windows overlap by half; each is drawn from its start until the "
          "next one takes over, and the vertical lines mark those joins. Pale red "
          "stretches were rejected by the quality gates; a break in the line is "
          "where no window found a cardiac peak.", id="diag-wave-note",
          cls=TextPresets.muted_sm),
        Div(waiting(), id="diag-wave", cls="w-full pt-2 overflow-x-auto"),
        *((DividerLine(),
           H4("Breathing"),
           P("Readout A takes the principal components of the torso strip below the face "
             "box, averaged to about 10 fps, and reports the rate of the most concentrated "
             "one; readout B follows the strip's vertical shift and decides nothing. The "
             "trace is A's chosen component, scaled to a largest magnitude of 1.",
             cls=TextPresets.muted_sm),
           Div(waiting(), id="diag-rr", cls="font-mono text-xs pt-1"),
           Div(waiting(), id="diag-rr-wave", cls="w-full pt-2"))
          if RR_ENABLED else ()),
        header=card_heading("Diagnostics", "every number behind the reading",
                            chip("diag-chip", "idle")),
        cls=PANEL)

    # `cols` is omitted deliberately: passing it propagates to every breakpoint
    # and defeats the per-breakpoint values that make col-span layouts work.
    # Title is returned alongside the Container, not inside it. FastHTML hoists
    # HEAD elements only from a tuple returned by the handler; nested in the body
    # it renders as ordinary markup and the tab keeps the framework default.
    return Title("CRVSE Live Vitals"), Container(
        NavBar(chip("build-chip", "research only · not a medical device",
                    LabelT.secondary),
               brand=Div(H3("CRVSE live vitals"),
                         Subtitle("camera heart-rate research demo")),
               cls="rounded-2xl border border-border bg-card/80 px-3 shadow-sm"),
        Div(vitals,
            Grid(capture, detail, cols_xl=7, cols_lg=7, cols_md=1, cols_sm=1),
            trend,
            Accordion(AccordionItem("Diagnostics", diagnostics, open=False),
                      multiple=False),
            cls="space-y-6 pt-2"),
        P(DISCLAIMER, cls=(TextPresets.muted_sm, "pt-8 pb-4")),
        Script(src="/static/capture.js?v=20261111-1"),
        cls=("space-y-4", ContainerT.xl))


def parse_args(argv=None):
    """Reads the server's switches. An unknown one stops with a usage line rather than
    being ignored."""
    parser = argparse.ArgumentParser(prog="python -m app.live_vitals.web.app",
                                     description="The CRVSE live vitals research demo.")
    parser.add_argument("--https", action="store_true",
                        help="serve HTTPS on the LAN, for a phone (needs the certificates)")
    parser.add_argument("--rr", action="store_true",
                        help="show the experimental breathing tile")
    parser.add_argument("--debug", action="store_true",
                        help="print a capture report to this terminal after every analysis")
    return parser.parse_args(argv)


def configure(args):
    """Sets the switches the handlers read."""
    global RR_ENABLED, DEBUG_REPORT
    RR_ENABLED = args.rr
    DEBUG_REPORT = config.DEBUG_REPORT or args.debug


def main():
    """Runs the server, over HTTPS when certificates are available and requested."""
    import uvicorn

    args = parse_args()
    configure(args)
    # This server's own messages - refused uploads, failed analyses with their
    # tracebacks - go to the terminal alongside uvicorn's.
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    removed = sweep_stale_captures()
    if removed:
        log.info("removed %d capture file(s) an earlier run left in %s",
                 removed, tempfile.gettempdir())

    use_https = args.https
    key = CERT_DIR / "qualityphys-local-key.pem"
    crt = CERT_DIR / "qualityphys-local.pem"

    # uvicorn is given the application object rather than an import string.
    # This module is `app.live_vitals.web.app` inside a package also named
    # `app`, so resolving it by name finds the package instead of this module.
    if use_https and key.exists() and crt.exists():
        # HTTPS is the phone-testing mode, so it listens on the LAN.
        announce("https", 8443)
        uvicorn.run(app, host="0.0.0.0", port=8443,
                    ssl_keyfile=str(key), ssl_certfile=str(crt),
                    timeout_graceful_shutdown=5)
    else:
        if use_https:
            print(f"no certificates in {CERT_DIR}; serving HTTP on this machine only")
        # Plain HTTP stays on this machine. A phone could not use it anyway - browsers
        # allow the camera only over HTTPS or on localhost - and a server listening on
        # the LAN answers everyone on it.
        announce("http", 8000, lan=False)
        # A browser left on the page holds a keep-alive connection open and polls
        # /api/framing every second. uvicorn's graceful shutdown waits for open
        # connections indefinitely by default, so Ctrl+C hangs until the browser
        # gives up. Five seconds is long enough for a real request to finish.
        uvicorn.run(app, host="127.0.0.1", port=8000, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()