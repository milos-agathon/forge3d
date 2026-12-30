import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import transcribe_feedback as cli


@pytest.fixture
def transcript(tmp_path, monkeypatch):
    audio = tmp_path / "input.ogg"
    audio.write_bytes(b"recording")
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    output = tmp_path / "words.txt"
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    argv = ["transcribe", "--audio", str(audio), "--model-path", str(model)]
    argv.extend(["--ffmpeg", sys.executable, "--output", str(output)])
    monkeypatch.setattr(sys, "argv", argv)
    return audio, output


@pytest.mark.parametrize("alias", ["same", "hardlink"])
def test_rejects_input_alias_before_running_ffmpeg(transcript, monkeypatch, alias):
    audio, output = transcript
    if alias == "hardlink":
        os.link(audio, output)
    else:
        sys.argv[-1] = str(audio)
    monkeypatch.setattr(cli, "ensure_ffmpeg", lambda _: pytest.fail("ffmpeg setup"))
    with pytest.raises(SystemExit, match="input audio"):
        cli.main()
    assert audio.read_bytes() == b"recording"


def test_model_download_preserves_a_file_at_the_old_staging_path(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"model")
    destination = tmp_path / "model.bin"
    recording = tmp_path / "model.bin.part"
    recording.write_bytes(b"recording")
    cli.download_file(source.as_uri(), destination)
    assert recording.read_bytes() == b"recording"
    assert destination.read_bytes() == b"model"


def test_short_model_download_is_not_published(tmp_path, monkeypatch):
    from io import BytesIO

    response = BytesIO(b"short")
    response.headers = {"Content-Length": "12"}
    monkeypatch.setattr(cli.urllib.request, "urlopen", lambda _: response)
    destination = tmp_path / "model.bin"
    destination.write_bytes(b"previous")
    with pytest.raises(OSError, match="Incomplete model download"):
        cli.download_file("unused", destination)
    assert destination.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [destination]


def test_rejects_model_as_output(transcript):
    audio, _ = transcript
    model = audio.with_name("model.bin")
    sys.argv[-1] = str(model)
    with pytest.raises(SystemExit, match="differ from the model"):
        cli.main()
    assert model.read_bytes() == b"model"


@pytest.mark.parametrize("result", ["error", "missing", "empty", "ok"])
def test_only_publish_a_successful_transcript(transcript, monkeypatch, result):
    audio, output = transcript
    output.write_text("previous")
    before = set(output.parent.iterdir())

    def run(command, *, check, cwd):
        assert check and output.read_text() == "previous"
        spec = command[command.index("-af") + 1]
        stage = Path(cwd) / spec.split("destination=")[1].split(":format=")[0]
        if result != "missing":
            stage.write_text(" " if result == "empty" else "new")
        if result == "error":
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(cli.subprocess, "run", run)
    if result == "ok":
        cli.main()
        assert output.read_text() == "new"
    else:
        error = subprocess.CalledProcessError if result == "error" else SystemExit
        with pytest.raises(error):
            cli.main()
        assert output.read_text() == "previous"
    assert audio.read_bytes() == b"recording"
    assert set(output.parent.iterdir()) == before
