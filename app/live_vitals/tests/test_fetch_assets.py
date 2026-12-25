"""The asset script: what it downloads, what it refuses and what it leaves alone. Downloads come
from local files through file:// links, so no test touches the network."""
import hashlib
import re

from app.live_vitals import config
from app.live_vitals.scripts import fetch_assets as fa


def asset(tmp_path, content=b"model bytes", name="face-model", served=None):
    """An asset whose source is a local file holding `served` (by default its own content)."""
    source = tmp_path / f"{name}.source"
    source.write_bytes(content if served is None else served)
    return fa.Asset(name, source.as_uri(), hashlib.sha256(content).hexdigest(),
                    tmp_path / "Data" / f"{name}.bin")


def test_a_missing_file_is_downloaded_checked_and_put_in_place(tmp_path, monkeypatch):
    wanted = asset(tmp_path)
    monkeypatch.setattr(fa, "ASSETS", (wanted,))
    assert fa.main([]) == 0
    assert wanted.path.read_bytes() == b"model bytes"
    assert not list(wanted.path.parent.glob("*.part"))


def test_a_download_with_another_hash_is_deleted(tmp_path, monkeypatch, capsys):
    wanted = asset(tmp_path, served=b"tampered bytes")
    monkeypatch.setattr(fa, "ASSETS", (wanted,))
    assert fa.main([]) == 1
    assert "FAILED" in capsys.readouterr().out
    assert not wanted.path.exists()
    assert not list(wanted.path.parent.glob("*.part"))


def test_a_file_in_place_with_the_right_hash_is_left_alone(tmp_path, monkeypatch):
    wanted = asset(tmp_path)
    wanted.path.parent.mkdir(parents=True)
    wanted.path.write_bytes(b"model bytes")
    # A source that cannot be read: the file in place must not be downloaded again.
    monkeypatch.setattr(fa, "ASSETS", (fa.Asset(wanted.name, (tmp_path / "gone").as_uri(),
                                                wanted.sha256, wanted.path),))
    assert fa.main([]) == 0


def test_a_file_in_place_with_another_hash_is_reported_never_overwritten(tmp_path, monkeypatch,
                                                                          capsys):
    wanted = asset(tmp_path)
    wanted.path.parent.mkdir(parents=True)
    wanted.path.write_bytes(b"an older model")
    monkeypatch.setattr(fa, "ASSETS", (wanted,))
    assert fa.main([]) == 1
    assert "DIFFERENT" in capsys.readouterr().out
    assert wanted.path.read_bytes() == b"an older model"


def test_check_downloads_nothing(tmp_path, monkeypatch, capsys):
    wanted = asset(tmp_path)
    monkeypatch.setattr(fa, "ASSETS", (wanted,))
    assert fa.main(["--check"]) == 1
    assert "MISSING" in capsys.readouterr().out
    assert not wanted.path.exists()


def test_only_fetches_the_named_file(tmp_path, monkeypatch):
    face = asset(tmp_path, b"face", "face-model")
    weights = asset(tmp_path, b"weights", "weights")
    monkeypatch.setattr(fa, "ASSETS", (face, weights))
    assert fa.main(["--only", "weights"]) == 0
    assert weights.path.is_file() and not face.path.exists()


def test_the_pinned_files_are_the_apps_own():
    pinned = {asset.name: asset for asset in fa.ASSETS}
    assert pinned["face-model"].path == config.MP_MODEL
    assert pinned["weights"].path == config.PHYSNET_CKPT
    assert pinned["weights-v3"].path == config.PHYSNET_V3_CKPT
    for asset_ in fa.ASSETS:
        assert asset_.url.startswith("https://")
        assert asset_.url.rsplit("/", 1)[1] == asset_.path.name
        assert len(asset_.sha256) == 64 and int(asset_.sha256, 16) >= 0
    # Weights come from one revision of a published repository, never a moving branch.
    for name in ("weights", "weights-v3"):
        assert re.search(r"/resolve/[0-9a-f]{40}/", pinned[name].url)