"""Verify the viewer exposes its order-independent transparency IPC controls."""


class TestOitViewerIpc:
    """Test OIT IPC functions exist in viewer_ipc module."""

    def test_set_oit_enabled_callable(self):
        """set_oit_enabled is callable."""
        from forge3d import viewer_ipc
        assert callable(viewer_ipc.set_oit_enabled)

    def test_get_oit_mode_callable(self):
        """get_oit_mode is callable."""
        from forge3d import viewer_ipc
        assert callable(viewer_ipc.get_oit_mode)
