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


@skipUnless(find_spec("PyQt5") is not None, "optional PyQt5 dependency is unavailable")
def test_camera_plan_history_and_compact_layout():
    result = subprocess.run(
        [sys.executable, "-B", "-c",
         "from tests.test_ui_v2_smoke import _check_desktop; _check_desktop()"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        env=dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONUTF8="1"), timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def _check_desktop():
    import time
    from unittest.mock import Mock, patch

    import numpy as np
    from ui.main_v2 import PlanningMainWindowV2, create_application
    from planning.construct import ScrewCandidate
    from planning.plan import Plan
    from planning.coords import CTGeometry, Volume
    from PyQt5.QtCore import QPoint

    app = create_application()
    window = PlanningMainWindowV2()
    window.resize(1280, 700)
    window.show()
    plot = Mock()
    viewport = window.viewport
    viewport.plotter = plot
    levels = ("T7", "T8", "T9")
    pools = {}
    for i, level in enumerate(levels):
        for side, x in (("L", 5.), ("R", 12.)):
            plan = Plan([x, 15., 15.-5*i], [0., -1., 0.], 10., 3.)
            pools[level, side] = [ScrewCandidate(level, side, plan, tulip_center_lps=plan.entry)]
    volume = Volume(np.zeros((21, 21, 21)), CTGeometry([0]*3, [1]*3))
    case = dict(case_id="TEST_01", levels=levels, candidates_by_slot=pools, volume=volume,
                bone_mask=object(), metadata={"synthetic": True})

    def run():
        window.panels.run.click()
        deadline = time.monotonic() + 15
        while window.busy and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        assert not window.busy and window.last_error is None, window.last_error
        app.processEvents()

    try:
        with patch("ui.viewport_3d.bone_surface", return_value=object()), \
                patch("ui.viewport_3d.rod_mesh", return_value=object()):
            window._accept_case(case)
            assert "合成体模" in window.case_tag.text() and "TEST_01" in window.case_tag.text()
            assert "T8" in window.panels.case_hint.text() and "L3" not in window.case_tag.text()
            assert plot.view_vector.call_count == 1
            run()
            table = window.safety_table
            page = window.panels.tabs.widget(0)
            bottom = table.rowViewportPosition(5) + table.rowHeight(5)
            assert table.rowCount() == 6 and bottom <= table.viewport().height()
            assert table.viewport().mapTo(page.viewport(), QPoint(0, bottom)).y() <= page.viewport().height()
            assert table.horizontalScrollBar().maximum() == 0
            window.panels.tabs.setCurrentIndex(2)
            app.processEvents()
            assert window.panels.rod_table.horizontalScrollBar().maximum() == 0
            window.panels.tabs.setCurrentIndex(0)
            table.cellClicked.emit(2, 0)
            assert [view.title for view in window.mpr.views] == [
                "定位轴位 · T8 L", "沿钉纵切面 · T8 L", "沿钉横切面 · T8 L"]
            assert "定位轴位" in window.focus_label.text()
            window.orthogonal.click()
            assert all("T8" not in view.title for view in window.mpr.views)
            weights, smooth = window.panels.weights, window.panels.smooth
            weights.setCurrentIndex(weights.findData("safety_first"))
            smooth.setValue(.75)
            run()
            assert "安全优先" in window.cost_label.text() and "0.75" in window.cost_label.text()
            window.undo_button.click()
            assert weights.currentData() == "balanced" and smooth.value() == 0.
            assert "均衡" in window.cost_label.text() and "0.00" in window.cost_label.text()
            window.redo_button.click()
            assert weights.currentData() == "safety_first" and smooth.value() == .75
            assert plot.view_vector.call_count == 1 and not plot.reset_camera.called
            assert plot.add_mesh.called and all(c.kwargs["reset_camera"] is False
                                                for c in plot.add_mesh.call_args_list)
            viewport.reset_button.click()
            assert plot.view_vector.call_count == 2
            window._accept_case(dict(case, case_id="TEST_02", metadata={"synthetic": False}))
            assert "本地 CT" in window.case_tag.text() and "TEST_02" in window.case_tag.text()
            assert plot.view_vector.call_count == 3
            viewport.display(object(), None)
            assert plot.view_vector.call_count == 4
    finally:
        window.close()
