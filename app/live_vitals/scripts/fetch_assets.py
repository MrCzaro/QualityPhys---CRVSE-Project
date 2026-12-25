"""Downloads the files the app needs but the repository does not hold, each checked by its
SHA-256 before it is put in place.

  face-model   MediaPipe's face landmarker, float16 version 1: the file the app was validated
               with, from Google's versioned link -> Data/Phase3/face_landmarker.task
  weights      PhysNet v2 as published on Hugging Face (CC BY-NC-SA 4.0), at a fixed revision
               -> Data/Phase3/phase_3_physnet_v2_baseline_best.zip
  weights-v3   PhysNet v3, the registered candidate, published the same way
               -> Data/Phase3/phase_3_physnet_v3_A_seed42_last_bn.zip

A file already in place with the right hash is left alone; one in place with another hash is
reported and left, because this script never overwrites. A download whose hash differs is
deleted. The files' terms are in docs/data_sources.md.

Usage:
    python -m app.live_vitals.scripts.fetch_assets [--only NAME] [--check]
"""
import argparse
import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.live_vitals import config  # noqa: E402
from app.live_vitals.scripts.bench_outputs import file_sha256  # noqa: E402


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    sha256: str
    path: Path


ASSETS = (
    Asset("face-model",
          "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
          "float16/1/face_landmarker.task",
          "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
          config.MP_MODEL),
    Asset("weights",
          "https://huggingface.co/MrCzaro/hr_physnet_v2/resolve/"
          "0a02fc28a075c3c040e9fbe6bf8f742c7491de0a/phase_3_physnet_v2_baseline_best.zip",
          "f30fae250fb948e2aaece9aae5ec2d77fcc438d7ef1abbe54ae878a7eecee6b8",
          config.PHYSNET_CKPT),
    Asset("weights-v3",
          "https://huggingface.co/MrCzaro/hr_physnet_v3/resolve/"
          "ba5090dde3ad4256fb7db5441332b7c912cf050a/phase_3_physnet_v3_A_seed42_last_bn.zip",
          "3fab82a89f4863a70c18ddb3d8f8f7cbc0d923adf65f85b2d0aeaa56895e0600",
          config.PHYSNET_V3_CKPT),
)


def state(asset):
    """'missing', 'ok', or 'different' for the file in the asset's place."""
    if not asset.path.is_file():
        return "missing"
    return "ok" if file_sha256(asset.path) == asset.sha256 else "different"


def fetch(asset):
    """Downloads beside the target and moves the file into place only once its hash matches;
    a download whose hash differs is deleted and raises ValueError."""
    asset.path.parent.mkdir(parents=True, exist_ok=True)
    partial = asset.path.with_name(asset.path.name + ".part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(asset.url, timeout=60) as response, \
                open(partial, "wb") as handle:
            for block in iter(lambda: response.read(1 << 20), b""):
                digest.update(block)
                handle.write(block)
        if digest.hexdigest() != asset.sha256:
            raise ValueError(f"the download's SHA-256 is {digest.hexdigest()}, "
                             f"not {asset.sha256}")
        partial.replace(asset.path)
    finally:
        partial.unlink(missing_ok=True)


def shown(path):
    try:
        return path.relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="append", choices=[asset.name for asset in ASSETS],
                        help="fetch only this file; may be given more than once")
    parser.add_argument("--check", action="store_true",
                        help="check the files in place and download nothing")
    args = parser.parse_args(argv)

    failed = False
    for asset in ASSETS:
        if args.only and asset.name not in args.only:
            continue
        found = state(asset)
        if found == "ok":
            print(f"ok         {asset.name}: {shown(asset.path)}")
        elif found == "different":
            print(f"DIFFERENT  {asset.name}: {shown(asset.path)} has another SHA-256; "
                  f"left as it is")
            failed = True
        elif args.check:
            print(f"MISSING    {asset.name}: {shown(asset.path)}")
            failed = True
        else:
            try:
                fetch(asset)
                print(f"fetched    {asset.name}: {shown(asset.path)}")
            except (OSError, ValueError) as error:
                print(f"FAILED     {asset.name}: {error}")
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())