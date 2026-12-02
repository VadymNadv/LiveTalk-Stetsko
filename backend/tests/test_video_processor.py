import shutil
import subprocess

import pytest

import video_processor as vp

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="потрібен ffmpeg")


def make_clip(path, seconds, size="256x272"):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=25:duration={seconds}",
         "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )


def make_audio(path, seconds):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=frequency=220:duration={seconds}",
         "-ar", "22050", str(path)],
        check=True,
    )


def stream_durations(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return {kind: float(dur) for kind, dur in (line.split(",") for line in out.strip().splitlines())}


@pytest.fixture
def pool(tmp_path, monkeypatch):
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir()
    make_clip(pool_dir / "a.mp4", 2)
    make_clip(pool_dir / "b.mp4", 3)
    make_clip(pool_dir / "c.mp4", 2, size="320x240")  # інший розмір — має нормалізуватись
    monkeypatch.setattr(vp, "VIDEO_POOL_DIR", pool_dir)
    return pool_dir


@pytest.mark.parametrize("seconds", [1.5, 12.0])
def test_video_covers_whole_audio(pool, tmp_path, seconds):
    audio = tmp_path / "a.wav"
    make_audio(audio, seconds)
    out = tmp_path / "out.mp4"

    vp.generate_video_from_pool(str(audio), str(out))

    d = stream_durations(out)
    assert d["audio"] == pytest.approx(seconds, abs=0.1)  # звук не обрізаний
    assert d["video"] >= seconds - 0.1


def test_empty_pool_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(vp, "VIDEO_POOL_DIR", tmp_path)
    audio = tmp_path / "a.wav"
    make_audio(audio, 1)
    with pytest.raises(FileNotFoundError):
        vp.generate_video_from_pool(str(audio), str(tmp_path / "o.mp4"))


def test_persona_pool_uses_only_its_folder(tmp_path, monkeypatch):
    (tmp_path / "alice").mkdir()
    make_clip(tmp_path / "alice" / "clip_0.mp4", 2)
    make_clip(tmp_path / "legacy.mp4", 2)  # кліп в корені пулу не належить постаті
    monkeypatch.setattr(vp, "VIDEO_POOL_DIR", tmp_path)
    assert vp.has_pool("alice")
    assert not vp.has_pool("bob")
    assert [p.name for p, _ in vp._pool("alice")] == ["clip_0.mp4"]


def test_video_from_photo(tmp_path):
    photo = tmp_path / "p.jpg"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=400x500",
                    "-frames:v", "1", str(photo)], check=True)
    audio = tmp_path / "a.wav"
    make_audio(audio, 3)
    out = tmp_path / "o.mp4"

    vp.generate_video_from_photo(str(photo), str(audio), str(out))

    d = stream_durations(out)
    assert d["audio"] == pytest.approx(3, abs=0.1)
    assert d["video"] == pytest.approx(3, abs=0.15)
