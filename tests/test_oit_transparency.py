"""Verify the viewer exposes its order-independent transparency IPC controls."""


class TestOitViewerIpc:
    """Check OIT command and response forwarding."""

    def test_set_oit_enabled_callable(self, monkeypatch):
        from forge3d import viewer_ipc

        sock = object()
        reply = {"ok": True, "mode": "wboit"}
        sent = []

        def send_ipc(connection, command):
            assert connection is sock
            sent.append(command)
            return reply

        monkeypatch.setattr(viewer_ipc, "send_ipc", send_ipc)
        assert viewer_ipc.set_oit_enabled(sock, True, mode="wboit") == reply
        assert viewer_ipc.get_oit_mode(sock) == reply
        assert sent == [
            {"cmd": "set_oit_enabled", "enabled": True, "mode": "wboit"},
            {"cmd": "get_oit_mode"},
        ]
