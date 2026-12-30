"""Camera demo anti-aliasing argument and viewer IPC tests."""

import importlib.util
import json
import socket
import subprocess
import sys
from io import StringIO
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("forge3d")
import forge3d.viewer

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def camera_demo(monkeypatch):
    example = REPO_ROOT / "examples" / "camera_animation_demo.py"
    monkeypatch.syspath_prepend(str(example.parent))
    spec = importlib.util.spec_from_file_location("camera_animation_demo", example)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestTaaIpcProtocol:
    """Test P1.4 TAA IPC protocol support."""

    def test_ipc_taa_request_handling(self):
        root = REPO_ROOT / "src/viewer"
        request = (root / "ipc/protocol/request.rs").read_text(encoding="utf-8")
        translate = (root / "ipc/protocol/translate/core.rs").read_text(encoding="utf-8")
        commands = (root / "cmd/effects_command.rs").read_text(encoding="utf-8")
        assert "SetTaaEnabled { enabled: bool }" in request
        assert "GetTaaStatus => custom" in request
        assert "Some(ViewerCmd::SetTaaEnabled { enabled: *enabled })" in translate
        assert "IpcRequest::GetTaaStatus => Some(ViewerCmd::GetTaaStatus)" in translate
        assert "viewer.set_taa_enabled(*enabled);" in commands
        assert "ViewerCmd::GetTaaStatus => {" in commands


class TestTaaFunctionWiring:
    """Test TAA parameter wiring through functions."""

    @pytest.mark.parametrize("export", [False, True])
    @pytest.mark.parametrize("enabled", [False, True])
    def test_ipc_set_taa_enabled_call(self, camera_demo, monkeypatch, tmp_path, export, enabled):
        process = Mock(stdout=StringIO("FORGE3D_VIEWER_READY port=12345\n"))
        process.poll.return_value = 0
        socket_connection = Mock()
        socket_connection.recv.return_value = b'{"ok": true}\n'
        monkeypatch.setattr(subprocess, "Popen", Mock(return_value=process))
        monkeypatch.setattr(socket, "socket", Mock(return_value=socket_connection))
        monkeypatch.setattr(forge3d.viewer, "_find_viewer_binary", lambda: "fake_viewer")
        monkeypatch.setattr(camera_demo, "time", Mock())
        monkeypatch.setattr(camera_demo, "_drain_viewer_output", Mock())
        animation = Mock()
        animation.get_frame_count.return_value = 0
        animation.evaluate.return_value = None

        if export:
            camera_demo.export_animation_frames(
                tmp_path / "input.tif", animation, tmp_path / "frames", taa_enabled=enabled,
            )
        else:
            camera_demo.run_interactive_preview(
                tmp_path / "input.tif", animation, taa_enabled=enabled,
            )

        messages = [json.loads(call.args[0]) for call in socket_connection.sendall.call_args_list]
        expected = [{"cmd": "set_terrain", "zscale": 0.15}]
        if enabled:
            expected.append({"cmd": "set_taa_enabled", "enabled": True})
        expected.append({"cmd": "close"})
        assert messages == expected


class TestPhase1FlagsComplete:
    """Test all Phase 1 CLI flags are exposed."""

    def test_p1_3_taa_flags(self, camera_demo, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(sys, "argv", ["camera_animation_demo.py", "--help"])
        with pytest.raises(SystemExit) as stopped:
            camera_demo.main()
        assert stopped.value.code == 0
        help_text = capsys.readouterr().out
        for option in ("--debug-velocity", "--jitter", "--no-jitter", "--taa", "--no-taa", "--taa-history-weight"):
            assert option in help_text
        assert "shimmer" in help_text
        assert "ghosting" in help_text

        dem = tmp_path / "input.tif"
        dem.touch()
        animation = object()
        monkeypatch.setattr(camera_demo, "create_orbit_animation", Mock(return_value=animation))
        monkeypatch.setattr(camera_demo, "preview_animation_interpolation", Mock())
        preview, export = Mock(), Mock()
        monkeypatch.setattr(camera_demo, "run_interactive_preview", preview)
        monkeypatch.setattr(camera_demo, "export_animation_frames", export)
        command = ["camera_animation_demo.py", "--dem", str(dem)]

        monkeypatch.setattr(sys, "argv", command)
        camera_demo.main()
        assert preview.call_args.kwargs["taa_enabled"] is False
        assert preview.call_args.kwargs["taa_history_weight"] == 0.9
        export.assert_not_called()

        monkeypatch.setattr(sys, "argv", command + [
            "--taa", "--taa-history-weight", "0.65", "--jitter", "--debug-velocity",
        ])
        camera_demo.main()
        assert preview.call_args.kwargs["taa_enabled"] is True
        assert preview.call_args.kwargs["taa_history_weight"] == 0.65
        assert "Motion vector debug visualization enabled" in capsys.readouterr().out

        monkeypatch.setattr(sys, "argv", command + [
            "--taa", "--no-taa", "--no-jitter", "--export", str(tmp_path / "frames"),
        ])
        camera_demo.main()
        assert export.call_args.kwargs["taa_enabled"] is False
        assert export.call_args.kwargs["taa_history_weight"] == 0.9


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
