from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
import traceback

from PyQt5.QtCore import QEventLoop, QTimer


def _wait_for_planning(window):
    loop = QEventLoop()
    timer = QTimer()
    deadline = time.monotonic() + 150

    def check():
        if not window.busy or time.monotonic() > deadline:
            loop.quit()

    timer.timeout.connect(check)
    window.load_demo(auto_plan=True)
    timer.start(50)
    loop.exec_()
    timer.stop()
    if window.busy:
        raise TimeoutError("demo planning timed out")
    if window.last_error:
        raise RuntimeError(window.last_error)


def _exercise(app, window, output_dir):
    window.resize(1680, 1000)
    window.show()
    _wait_for_planning(window)
    s = window.session
    if sys.platform == "win32":
        assert window.panels.run.fontMetrics().inFont("规"), "Chinese UI font unavailable"
    assert s.construct is not None and s.objective_report.feasible
    assert window.safety_table.rowCount() == 6 and window.pre_post_table.rowCount() == 7
    assert window.feasibility_label.text() == "Feasible"
    assert window.undo_button.isEnabled() and not window.redo_button.isEnabled()
    original = s.construct.to_dict()
    window.undo_button.click()
    assert s.construct is None and s.objective_report is None
    assert not window.undo_button.isEnabled() and window.redo_button.isEnabled()
    assert window.safety_table.rowCount() == 0
    window.redo_button.click()
    assert s.construct.to_dict() == original and s.objective_report.feasible
    assert window.undo_button.isEnabled() and not window.redo_button.isEnabled()
    window.safety_table.cellClicked.emit(2, 0)
    assert window.mpr.plan is s.construct.screws[2].plan
    assert abs(window.mpr.views[2].image.normal_lps @ window.mpr.plan.axis - 1.) < 1e-9
    window.orthogonal.click()
    assert window.mpr.plan is None
    combo = window.window_controls.preset
    assert combo.currentData() == "bone"
    combo.setCurrentIndex(combo.findData("soft_tissue"))
    assert (s.window_level, s.window_width) == (40., 400.)
    for view in window.mpr.views:
        assert (view.image.window_level, view.image.window_width) == (40., 400.)
    paths = s.export_report(output_dir, title="L3–L5 置钉规划 · 合成体模")
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["construct"] == original and payload["objective_report"]["feasible"]
    assert len(payload["spinopelvic_pre_post"]) == 7
    assert "Feasible" in paths["html"].read_text(encoding="utf-8")
    app.processEvents()
    screenshot = Path(output_dir) / "ui_v2_main.png"
    if not window.grab().save(str(screenshot)):
        raise OSError("could not save UI screenshot")
    return dict(theme=app.theme_name, platform=app.platformName(),
                viewport="placeholder" if window.viewport.plotter is None else "3d",
                safety_rows=window.safety_table.rowCount(), pre_post_rows=window.pre_post_table.rowCount(),
                status=window.feasibility_label.text(), undo_redo=True, oblique=True,
                evaluated=window.last_search.evaluated_count, feasible=window.last_search.feasible_count,
                session=s.summary(), screenshot=str(screenshot))


def run_smoke(app, window, output_dir):
    try:
        try:
            result = _exercise(app, window, output_dir)
        finally:
            window.close()
            app.processEvents()
        result["runner_closed"] = window.runner.closed
        result["task_threads"] = [t.name for t in threading.enumerate()
                                  if t.name.startswith("PlanningTask")]
        assert result["runner_closed"] and not result["task_threads"]
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))
        return 0
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return 1
