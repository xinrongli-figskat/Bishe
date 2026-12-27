from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if "--offscreen-smoke" in sys.argv:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

from ui import theme
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
    QShortcut, QSplitter, QStatusBar, QVBoxLayout, QWidget,
)

from app import (
    PlanningSession, TaskRunner, WEIGHT_PRESETS, build_demo_l3_l5_case,
    load_volume_and_mask, run_construct_planning,
)
from ui.mpr_panel import MprPanel, WindowControls
from ui.planning_panels import PlanningPanels, WorkflowBar
from ui.theme import ACCENT, MUTED, SAFETY_COLORS, button, icon, label
from ui.viewport_3d import Viewport3D


def _bar(name, height):
    bar = QFrame()
    bar.setObjectName(name)
    bar.setFixedHeight(height)
    row = QHBoxLayout(bar)
    row.setContentsMargins(16, 0, 16, 0)
    row.setSpacing(10)
    return bar, row


def _separator():
    line = QFrame()
    line.setObjectName("rule")
    line.setFixedHeight(22)
    return line


class PlanningMainWindowV2(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SpinePlan  ·  脊柱置钉规划工作站")
        self.resize(1570, 966)
        self.setMinimumSize(1120, 700)
        self.session = PlanningSession("—")
        self.runner = TaskRunner()
        self._job = None
        self._autorun = False
        self._pools = {}
        self._levels = ()
        self.last_error = None
        self.last_search = None
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._poll)
        self._build()
        self._connect()
        self._refresh()

    @property
    def busy(self):
        return self._job is not None

    def _build(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header, row = _bar("header", 54)
        brand = label("SpinePlan", "brand")
        logo = icon("layer-group", ACCENT)
        if logo:
            self.setWindowIcon(logo)
            mark = QLabel()
            mark.setPixmap(logo.pixmap(28, 28))
            row.addWidget(mark)
        row.addWidget(brand)
        row.addWidget(label("置钉规划"))
        row.addStretch()
        self.workflow = WorkflowBar()
        row.addWidget(self.workflow)
        row.addStretch()
        self.case_tag = label("未载入", "mark")
        self.case_tag.setFixedHeight(32)
        row.addWidget(self.case_tag)
        self.export_button = button("导出报告", "file-export")
        row.addWidget(self.export_button)
        layout.addWidget(header)

        tools, row = _bar("toolbar", 48)
        self.demo_button = button("演示病例", "cubes")
        self.undo_button = button("撤销", "undo", tip="Ctrl+Z")
        self.redo_button = button("重做", "redo", tip="Ctrl+Y")
        self.window_controls = WindowControls()
        self.orthogonal = button("正交切面", "th-large")
        self.oblique = button("单钉斜切", "crosshairs", tip="定位轴位 + 沿钉纵切面和横切面")
        self.orthogonal.setCheckable(True)
        self.oblique.setCheckable(True)
        for widget in (self.demo_button, _separator(), self.undo_button, self.redo_button,
                       _separator(), self.window_controls):
            row.addWidget(widget)
        row.addStretch()
        self.focus_label = label("CT · LPS")
        row.addWidget(self.focus_label)
        row.addWidget(self.orthogonal)
        row.addWidget(self.oblique)
        layout.addWidget(tools)

        container = QHBoxLayout()
        container.setContentsMargins(10, 8, 10, 8)
        layout.addLayout(container, 1)
        self.splitter = split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(10)
        split.setStyleSheet("QSplitter::handle:hover {background:#2d716f;}")
        split.setChildrenCollapsible(False)
        container.addWidget(split)
        canvas = QWidget()
        canvas.setMinimumWidth(560)
        grid = QGridLayout(canvas)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        for i in range(2):
            grid.setRowStretch(i, 1)
            grid.setColumnStretch(i, 1)
        self.mpr = MprPanel(grid)
        self.viewport = Viewport3D()
        grid.addWidget(self.viewport, 1, 1)
        split.addWidget(canvas)
        self.panels = PlanningPanels()
        split.addWidget(self.panels)
        split.setSizes([900, 640])
        split.handle(1).setToolTip("拖动调整四视图和规划面板宽度")
        self.safety_table = self.panels.safety_table
        self.pre_post_table = self.panels.metric_table

        status = QStatusBar()
        status.setSizeGripEnabled(False)
        self.setStatusBar(status)
        self.case_label = label("—")
        self.feasibility_label = label("待评估")
        self.cost_label = label("总代价  —")
        self.message = label("请选择演示病例或打开本地影像。")
        self.task_label = label("就绪", "mark")
        for widget in (self.case_label, _separator(), self.feasibility_label, _separator(),
                       self.cost_label, _separator()):
            status.addWidget(widget)
        status.addWidget(self.message, 1)
        status.addPermanentWidget(self.task_label)
        status.setFixedHeight(33)

    def _connect(self):
        panels = self.panels
        for btn in (panels.demo, self.demo_button):
            btn.clicked.connect(lambda: self.load_demo(auto_plan=True))
        for btn in (panels.export, self.export_button):
            btn.clicked.connect(self.choose_output)
        for btn in (panels.undo, self.undo_button):
            btn.clicked.connect(self.undo)
        for btn in (panels.redo, self.redo_button):
            btn.clicked.connect(self.redo)
        QShortcut(QKeySequence.Undo, self, activated=self.undo)
        QShortcut(QKeySequence.Redo, self, activated=self.redo)
        panels.local.clicked.connect(self.open_local)
        panels.run.clicked.connect(self.run_planning)
        panels.cancel.clicked.connect(self.cancel_task)
        panels.export_metrics.clicked.connect(self.export_metrics)
        panels.safety_table.cellClicked.connect(self.focus_screw)
        self.workflow.requested.connect(self.set_step)
        self.window_controls.changed.connect(self.set_window)
        self.orthogonal.clicked.connect(self.show_orthogonal)
        self.oblique.clicked.connect(lambda: self.focus_screw(max(0, self.safety_table.currentRow())))

    def set_step(self, step):
        self.session.set_step(step)
        self.workflow.set_step(step)
        self.panels.tabs.setCurrentIndex(2 if step == "review_and_export" else 0)

    def set_window(self, level, width):
        self.session.set_window(level, width)
        self.mpr.set_window(level, width)

    def show_orthogonal(self):
        self.orthogonal.setChecked(True)
        self.oblique.setChecked(False)
        self.focus_label.setText("CT · LPS")
        self.safety_table.clearSelection()
        if self.session.volume is not None:
            self.mpr.set_volume(self.session.volume)

    def focus_screw(self, row, column=0):
        plan = self.session.construct
        if plan is None or not 0 <= row < len(plan.screws):
            return
        screw = plan.screws[row]
        self.orthogonal.setChecked(False)
        self.oblique.setChecked(True)
        slot = f"{screw.level} {screw.side}"
        self.focus_label.setText(f"{slot} · 定位轴位 + 纵切 / 横切")
        self.safety_table.selectRow(row)
        self.mpr.focus(screw.plan, slot=slot)

    def _controls(self):
        s, p = self.session, self.panels
        idle = not self.busy
        for btn in (p.demo, self.demo_button, p.local, p.smooth, p.weights):
            btn.setEnabled(idle)
        for btn in (p.undo, self.undo_button):
            btn.setEnabled(idle and s.can_undo)
        for btn in (p.redo, self.redo_button):
            btn.setEnabled(idle and s.can_redo)
        for btn in (p.export, self.export_button):
            btn.setEnabled(idle and s.construct is not None)
        self.oblique.setEnabled(bool(s.construct and s.construct.screws))
        p.run.setEnabled(idle and bool(self._pools))
        p.cancel.setEnabled(not idle)

    def _refresh(self, *, new_case=False):
        s = self.session
        self.workflow.set_step(s.current_step)
        self.panels.update_tables(s)
        self.show_orthogonal()
        self.viewport.display(s.bone_mask, s.construct, new_case=new_case)
        self.case_label.setText("病例   " + s.case_id)
        report = s.objective_report
        state, color = "待评估", MUTED
        if report is not None:
            state = "Feasible" if report.feasible else "Infeasible"
            color = SAFETY_COLORS["green" if report.feasible else "red"]
        self.feasibility_label.setText(state)
        self.feasibility_label.setStyleSheet(f"color:{color};font-weight:bold;")
        version = s.plan_version
        description = ""
        if version and version["weight_preset"]:
            weights = self.panels.weights
            index = weights.findData(version["weight_preset"])
            if index >= 0:
                weights.setCurrentIndex(index)
                description = weights.currentText()
            else:
                description = "自定义"
            if version["smooth_lambda"] is not None:
                self.panels.smooth.setValue(version["smooth_lambda"])
                description += f" · λ {version['smooth_lambda']:.2f}"
            description += " · "
        self.cost_label.setText(description + "总代价 " + (f"{report.total_cost:.4f}" if report else "—"))
        self._controls()

    def undo(self):
        if not self.busy and self.session.undo():
            self._refresh()
            self.message.setText("已撤销，恢复上一版" if self.session.construct else "已撤销，暂无方案")

    def redo(self):
        if not self.busy and self.session.redo():
            self._refresh()
            self.message.setText("已恢复构造方案及评分")

    def _submit(self, kind, work):
        if self.busy:
            return
        self.last_error = None
        self._job = (kind, self.runner.submit(kind, work))
        self.panels.progress.setValue(0)
        self.task_label.setText("处理中  0%")
        self.message.setText(kind)
        self._controls()
        self._timer.start()

    def load_demo(self, auto_plan=False):
        if not self.busy:
            self._autorun = auto_plan
            self._submit("demo", lambda token, progress: build_demo_l3_l5_case(
                token=token, report_progress=progress))

    def open_local(self):
        formats = "CT / Mask (*.mha *.mhd *.nii.gz *.nii)"
        ct, _ = QFileDialog.getOpenFileName(self, "选择 CT 体数据", "", formats)
        if not ct:
            return
        mask, _ = QFileDialog.getOpenFileName(
            self, "选择对应骨掩膜（取消则仅加载 CT）", str(Path(ct).parent), formats)

        def load(token, progress):
            progress(.15, "读取本地影像")
            volume, bone = load_volume_and_mask(ct, mask or None)
            token.check()
            return dict(case_id="LOCAL", volume=volume, bone_mask=bone)

        self._submit("local", load)

    def _accept_case(self, data):
        self.session = PlanningSession(data["case_id"], volume=data["volume"],
                                       bone_mask=data["bone_mask"], anatomy=data.get("anatomy"),
                                       pre_post_rows=data.get("pre_post_rows"),
                                       metadata=data.get("metadata"))
        self.session.set_window(*self.mpr.window)
        self._pools = data.get("candidates_by_slot", {})
        self._levels = tuple(data.get("levels") or dict.fromkeys(level for level, _ in self._pools))
        self.last_search = None
        kind = "合成体模" if self.session.metadata.get("synthetic") else "本地 CT"
        levels = " / ".join(self._levels)
        tag = " · ".join(filter(None, (kind, self.session.case_id, levels)))
        self.case_tag.setToolTip(tag)
        self.case_tag.setText(self.case_tag.fontMetrics().elidedText(tag, Qt.ElideMiddle, 244))
        if self._pools:
            count = sum(len(pool) for pool in self._pools.values())
            sides = {side for _, side in self._pools}
            laterality = "双侧" if len(sides) == 2 else ("左侧" if "L" in sides else "右侧")
            hint = f"{laterality} {len(self._pools)} 个槽位 · {count} 个候选"
        else:
            hint = "浏览模式 · 未提供分节候选池"
        self.panels.case_hint.setText(f"{tag} · {hint}")
        self.set_step("anatomy_and_landmarks")
        self._refresh(new_case=True)
        self.message.setText("影像已载入")

    def run_planning(self):
        if self.busy or not self._pools:
            return
        self.set_step("construct_planning")
        # Stage the result in a private session. Only the GUI thread commits
        # to the visible session and its undo history after successful completion.
        staged = PlanningSession(self.session.case_id, metadata=self.session.metadata)
        options = dict(candidates_by_slot=self._pools, levels=self._levels,
                       weights=WEIGHT_PRESETS[self.panels.weights.currentData()],
                       smooth_lambda=self.panels.smooth.value())
        self._submit("plan", lambda token, progress: run_construct_planning(
            staged, **options, token=token, report_progress=progress))

    def cancel_task(self):
        if self.busy and self.runner.cancel(self._job[1]):
            self.panels.cancel.setEnabled(False)
            self.message.setText("正在取消，等待当前计算步骤结束…")

    def _error(self, message):
        self.last_error = message
        self.task_label.setText("未完成")
        self.message.setText(message)
        self.message.setToolTip(message)

    def _poll(self):
        if not self.busy:
            return
        kind, key = self._job
        rec = self.runner.get(key)
        percent = round(rec.progress * 100)
        self.panels.progress.setValue(percent)
        self.task_label.setText(f"处理中  {percent}%")
        if rec.status in ("running", "pending"):
            if rec.message and self.panels.cancel.isEnabled():
                self.message.setText(rec.message)
            return
        self._timer.stop()
        self._job = None
        self.runner.discard(key)
        self.task_label.setText("就绪")
        self._controls()
        if rec.status == "cancelled":
            self.message.setText("任务已取消，保留原有方案")
            return
        if rec.status == "failed":
            self._error("影像读取失败，请核对文件格式、掩膜与 CT 几何。" if kind == "local" else rec.error)
            return
        try:
            if kind == "plan":
                result = self.last_search = rec.result
                self.session.update_construct(result.best_plan, report=result.best_report)
                self._refresh()
                self.message.setText(f"规划完成    ·    {result.evaluated_count} 种组合    ·    "
                                     f"{result.feasible_count} 种可行")
            else:
                self._accept_case(rec.result)
                if kind == "demo" and self._autorun:
                    self.run_planning()
        except Exception as exc:
            self._error(str(exc))

    def choose_output(self):
        folder = QFileDialog.getExistingDirectory(self, "选择规划报告输出目录")
        if folder:
            try:
                self.session.export_report(folder)
                self.message.setText("已导出 construct_report.html 和 construct_report.json")
            except (OSError, ValueError) as exc:
                self._error(str(exc))

    def export_metrics(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出对比表", "pre_post.csv", "CSV (*.csv)")
        if path:
            try:
                self.panels.write_metrics(path, self.session.pre_post_rows)
                self.message.setText("已导出 Pre/Post 对比表")
            except OSError as exc:
                self._error(str(exc))

    def closeEvent(self, event):
        self._timer.stop()
        self.cancel_task()
        self.runner.shutdown(wait=True)
        self.viewport.shutdown()
        super().closeEvent(event)


def create_application():
    app = QApplication.instance()
    if app is None:
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
        app = QApplication([sys.argv[0]])
    app.setApplicationName("SpinePlan")
    app.theme_name = theme.apply_theme(app)
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description="SpinePlan V2")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--offscreen-smoke", type=Path, metavar="OUTPUT_DIR")
    args = parser.parse_args(argv)
    if args.offscreen_smoke:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = create_application()
    window = PlanningMainWindowV2()
    if args.offscreen_smoke:
        from ui.smoke import run_smoke
        return run_smoke(app, window, args.offscreen_smoke)
    window.showMaximized()
    if args.demo:
        QTimer.singleShot(0, lambda: window.load_demo(auto_plan=True))
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
