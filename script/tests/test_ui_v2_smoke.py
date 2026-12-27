from __future__ import annotations

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import skipUnless


@skipUnless(find_spec("PyQt5") is not None, "optional PyQt5 dependency is unavailable")
def test_ui_v2_offscreen_desktop_workflow():
    """Drive the actual desktop entry in a fresh process, isolating all Qt imports."""
    script = Path(__file__).resolve().parents[1]
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONUTF8="1")
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "规划验收"
        proc = subprocess.run(
            [sys.executable, "-B", str(script / "ui" / "main_v2.py"), "--demo",
             "--offscreen-smoke", str(target)], cwd=script.parent,
            env=env, capture_output=True, text=True, encoding="utf-8", timeout=200,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = json.loads(proc.stdout)
        assert data["platform"] == "offscreen" and data["viewport"] == "placeholder"
        assert (data["safety_rows"], data["pre_post_rows"], data["status"]) == (6, 7, "Feasible")
        assert data["undo_redo"] and data["oblique"]
        assert data["runner_closed"] and data["task_threads"] == []
        state = data["session"]
        assert (state["window_level"], state["window_width"]) == (40., 400.)
        assert state["can_undo"] and not state["can_redo"]
        assert state["feasible"] and state["rod_count"] == 2 and state["screw_count"] == 6
        report = json.loads((target / "construct_report.json").read_text(encoding="utf-8"))
        assert report["construct"]["metadata"]["synthetic"]
        assert len(report["construct"]["screws"]) == 6
        assert len(report["spinopelvic_pre_post"]) == 7
        assert report["objective_report"]["feasible"]
        document = (target / "construct_report.html").read_text(encoding="utf-8")
        assert "Feasible" in document and "L3" in document and "L5" in document
        assert (target / "ui_v2_main.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
