import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import agent


def _make_fake_apotheosis(root: Path) -> Path:
    python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("", encoding="utf-8")
    return python


def _fake_popen_cm(wait_side_effect=None, return_value=0):
    bridge = MagicMock()
    if wait_side_effect is not None:
        bridge.wait.side_effect = wait_side_effect
    else:
        bridge.wait.return_value = return_value
    cm = MagicMock()
    cm.__enter__.return_value = bridge
    cm.__exit__.return_value = False
    return cm, bridge


class ApotheosisLauncherTest(unittest.TestCase):
    def test_play_apotheosis_uses_apotheosis_home_and_passes_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "custom_apotheosis"
            python = _make_fake_apotheosis(root)
            cm, bridge = _fake_popen_cm(return_value=0)
            with patch.dict(os.environ, {"APOTHEOSIS_HOME": str(root)}, clear=False), \
                 patch.object(agent.subprocess, "Popen", return_value=cm) as popen:
                code = agent.play_apotheosis(["--seed", "4HIXW67JZKXZ2", "--act1"])
            self.assertEqual(code, 0)
            bridge.wait.assert_called_once()
            args, kwargs = popen.call_args
            self.assertEqual(
                args[0],
                [str(python.resolve()), "-X", "utf8", "-m", "sts_bridge.play", "--seed", "4HIXW67JZKXZ2", "--act1"],
            )
            self.assertEqual(kwargs["cwd"], root.resolve())
            self.assertEqual(kwargs["env"]["OPENBLAS_NUM_THREADS"], "1")
            self.assertEqual(kwargs["env"]["OMP_NUM_THREADS"], "1")

    def test_play_apotheosis_defaults_to_localappdata(self):
        with tempfile.TemporaryDirectory() as tmp:
            localappdata = Path(tmp)
            root = localappdata / "Apotheosis"
            python = _make_fake_apotheosis(root)
            cm, _ = _fake_popen_cm(return_value=0)
            env = {k: v for k, v in os.environ.items() if k != "APOTHEOSIS_HOME"}
            env["LOCALAPPDATA"] = str(localappdata)
            with patch.dict(os.environ, env, clear=True), \
                 patch.object(agent.subprocess, "Popen", return_value=cm) as popen:
                code = agent.play_apotheosis([])
            self.assertEqual(code, 0)
            args, kwargs = popen.call_args
            self.assertEqual(args[0], [str(python.resolve()), "-X", "utf8", "-m", "sts_bridge.play"])
            self.assertEqual(kwargs["cwd"], root.resolve())

    def test_play_apotheosis_missing_venv_raises_system_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"APOTHEOSIS_HOME": tmp}, clear=False):
                with self.assertRaises(SystemExit) as ctx:
                    agent.play_apotheosis([])
            self.assertIn("Apotheosis Python missing", str(ctx.exception))

    def test_play_apotheosis_keyboard_interrupt_waits_for_bridge_and_returns_130(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_fake_apotheosis(root)
            cm, bridge = _fake_popen_cm(wait_side_effect=[KeyboardInterrupt(), 0])
            with patch.dict(os.environ, {"APOTHEOSIS_HOME": str(root)}, clear=False), \
                 patch.object(agent.subprocess, "Popen", return_value=cm):
                code = agent.play_apotheosis([])
            self.assertEqual(code, 130)
            self.assertEqual(bridge.wait.call_count, 2)

    def test_main_dispatches_bare_invocation_and_play_subcommand(self):
        with patch.object(agent.sys, "argv", ["agent.py"]), \
             patch.object(agent, "play_apotheosis", return_value=0) as play:
            with self.assertRaises(SystemExit) as ctx:
                agent.main()
        self.assertEqual(ctx.exception.code, 0)
        play.assert_called_once_with([])

        with patch.object(agent.sys, "argv", ["agent.py", "play", "--advise"]), \
             patch.object(agent, "play_apotheosis", return_value=7) as play:
            with self.assertRaises(SystemExit) as ctx:
                agent.main()
        self.assertEqual(ctx.exception.code, 7)
        play.assert_called_once_with(["--advise"])

    def test_main_rejects_local_bridge_flags_before_play(self):
        stderr = io.StringIO()
        with patch.object(agent.sys, "argv", ["agent.py", "--port", "8766", "play"]), \
             patch("sys.stderr", stderr):
            with self.assertRaises(SystemExit) as ctx:
                agent.main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("Use agent.py play [game options]", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
