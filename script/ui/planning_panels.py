from __future__ import annotations

import csv
from math import isfinite
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QAbstractItemView, QButtonGroup, QComboBox, QDoubleSpinBox, QFrame, QGridLayout,
    QHBoxLayout, QHeaderView, QProgressBar, QScrollArea, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from app import WEIGHT_PRESETS, WORKFLOW_STEPS
from planning.metrics import pre_post_table_to_dict
from .theme import SAFETY_COLORS, SAFETY_NAMES, badge, button, label


def _num(value, precision=1):
    return f"{value:.{precision}f}" if value is not None and isfinite(value) else "—"


def _row(*widgets):
    layout = QHBoxLayout()
    layout.setSpacing(9)
    for item in widgets:
        if item is None:
            layout.addStretch()
        else:
            layout.addWidget(item)
    return layout


def _table(headers, height=30, *, tips=()):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    for col, tip in enumerate(tips):
        table.horizontalHeaderItem(col).setToolTip(tip)
    table.setWordWrap(height > 40)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.verticalHeader().hide()
    table.verticalHeader().setMinimumSectionSize(24)
    table.verticalHeader().setDefaultSectionSize(height)
    header = table.horizontalHeader()
    header.setObjectName("columns")
    header.setMinimumSectionSize(28)
    header.setSectionResizeMode(QHeaderView.Stretch)
    header.setFixedHeight(32)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
    return table


def _fixed_columns(table, widths):
    """Reserve short identifiers. Let the remaining columns share all spare width."""
    header = table.horizontalHeader()
    for col, width in widths.items():
        header.setSectionResizeMode(col, QHeaderView.Fixed)
        header.resizeSection(col, width)


def _fill(table, rows):
    table.clearContents()
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            item = QTableWidgetItem(str(value))
            item.setTextAlignment(Qt.AlignCenter)
            tip = table.horizontalHeaderItem(j).toolTip()
            item.setToolTip(f"{tip}  {value}" if tip else str(value))
            table.setItem(i, j, item)


class WorkflowBar(QWidget):
    requested = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        self.group = QButtonGroup(self)
        self.steps = []
        for i, caption in enumerate(("载入病例", "解剖定位", "构造规划", "复核导出")):
            if i:
                row.addWidget(label("──", "subtle"))
            step = button(f"0{i+1}   {caption}", role="step")
            step.setCheckable(True)
            step.clicked.connect(lambda checked, index=i: self.requested.emit(WORKFLOW_STEPS[index]))
            self.group.addButton(step)
            row.addWidget(step)
            self.steps.append(step)

    def set_step(self, step):
        index = WORKFLOW_STEPS.index(step)
        for i, btn in enumerate(self.steps):
            btn.setProperty("past", i < index)
            btn.setChecked(i == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)


class PlanningPanels(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("side")
        self.setMinimumWidth(478)
        self.setStyleSheet("""
            QFrame#side QPushButton, QFrame#side QComboBox, QFrame#side QDoubleSpinBox {
                min-height:26px; padding-top:0; padding-bottom:0;
            }
            QFrame#side QTabBar::tab { min-height:34px; }
            QFrame#side QTableWidget { font-size:12px; }
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(1, 2, 1, 4)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setObjectName("panelTabs")
        self.tabs.tabBar().setExpanding(True)
        root.addWidget(self.tabs)
        self._planning(self._page("规划与安全"))
        self._comparison(self._page("脊柱 · 骨盆"))
        self._rods(self._page("连接棒与导出"))

    def _page(self, name):
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        page = QWidget()
        area.setWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        self.tabs.addTab(area, name)
        return layout

    def _planning(self, layout):
        self.demo = button("加载 L3–L5 演示病例", "cubes")
        self.local = button("打开本地 CT / 掩膜", "folder-open")
        layout.addLayout(_row(self.demo, self.local))
        self.case_hint = label("打开本地影像，或用合成体模体验完整规划。")
        self.case_hint.setWordWrap(True)
        layout.addWidget(self.case_hint)
        block = QFrame()
        block.setObjectName("block")
        form = QGridLayout(block)
        form.setContentsMargins(8, 6, 8, 6)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(5)
        self.weights = QComboBox()
        names = {"balanced": "均衡", "safety_first": "安全优先",
                 "biomechanics_first": "力学优先", "rod_alignment_first": "顺棒优先"}
        for key in WEIGHT_PRESETS:
            self.weights.addItem(names[key], key)
        self.smooth = QDoubleSpinBox()
        self.smooth.setRange(0., 1000.)
        self.smooth.setSingleStep(.1)
        self.smooth.setDecimals(2)
        self.smooth.setToolTip("连接棒平滑系数，0 表示直接经过钉尾中心")
        self.run = button("运行多钉优化", "play", role="primary")
        self.cancel = button("取消", "stop")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        form.addWidget(label("权重预设"), 0, 0)
        form.addWidget(self.weights, 0, 1)
        form.addWidget(label("平滑系数 λ"), 0, 2)
        form.addWidget(self.smooth, 0, 3)
        form.addWidget(self.run, 1, 0, 1, 3)
        form.addWidget(self.cancel, 1, 3)
        form.addWidget(self.progress, 2, 0, 1, 4)
        form.setColumnStretch(1, 3)
        form.setColumnStretch(3, 2)
        layout.addWidget(block)
        self.undo = button("撤销", "undo", role="link")
        self.redo = button("重做", "redo", role="link")
        layout.addLayout(_row(label("逐钉安全明细", "heading"), None, self.undo, self.redo))
        self.counts = {key: badge("", color) for key, color in SAFETY_COLORS.items()}
        layout.addLayout(_row(*self.counts.values()))
        self.safety_table = _table(
            ["节段", "侧别", "规格", "GR", "状态", "穿出", "间隙", "尖余量", "斜角°", "填充%", "拔出力"],
            tips=["脊柱节段", "L 左侧 / R 右侧", "外径 × 长度 (mm)", "Gertzbein–Robbins 分级",
                  "安全反馈", "最大穿出量 (mm)", "最小剩余间隙 (mm)，取骨壁、椎管与钉尖最小余量",
                  "钉尖余量 (mm)", "入点斜角 (°)",
                  "椎弓根填充率 (%)", "估算拔出力 (N)"])
        self.safety_table.setCursor(Qt.PointingHandCursor)
        self.safety_table.setMinimumHeight(218)
        _fixed_columns(self.safety_table, {0: 34, 1: 34, 2: 56, 3: 28, 4: 46, 10: 50})
        layout.addWidget(self.safety_table)
        self.safety_note = label("选择任一螺钉，查看纵切与横切面。", "subtle")
        self.safety_note.setWordWrap(True)
        layout.addWidget(self.safety_note)
        layout.addStretch()

    def _comparison(self, layout):
        self.export_metrics = button("导出 CSV", "download")
        layout.addLayout(_row(label("脊柱–骨盆参数", "heading"), None, self.export_metrics))
        self.metric_table = _table(["指标", "单位", "Pre", "Post", "Delta", "参考说明"], 69)
        self.metric_table.setMinimumHeight(550)
        header = self.metric_table.horizontalHeader()
        for col, width in enumerate((90, 48, 53, 53, 55)):
            header.setSectionResizeMode(col, QHeaderView.Fixed)
            header.resizeSection(col, width)
        header.setMinimumSectionSize(46)
        layout.addWidget(self.metric_table)
        note = label("Delta = Post − Pre。演示数值为合成示例，参考说明仅供核查。")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch()

    def _rods(self, layout):
        layout.addWidget(label("连接棒参数", "heading"))
        self.rod_table = _table(
            ["侧别", "覆盖节段", "棒径", "材料", "最大弯角°", "最大偏距"],
            tips=["L 左侧 / R 右侧", "覆盖节段", "棒径 (mm)", "材料", "最大弯角 (°)", "最大钉尾偏距 (mm)"])
        self.rod_table.setFixedHeight(100)
        _fixed_columns(self.rod_table, {0: 38, 2: 56, 3: 72})
        layout.addWidget(self.rod_table)
        layout.addWidget(label("截骨契约", "heading"))
        self.osteotomy = label("暂无截骨方案")
        self.osteotomy.setWordWrap(True)
        layout.addWidget(self.osteotomy)
        layout.addSpacing(14)
        layout.addWidget(label("规划报告", "heading"))
        self.report_info = label("导出当前构造、目标评分与已有的 Pre/Post 对比数据。")
        self.report_info.setWordWrap(True)
        layout.addWidget(self.report_info)
        self.export = button("导出 HTML + JSON 报告", "file-export", role="primary")
        layout.addWidget(self.export)
        layout.addStretch()

    def update_tables(self, session):
        plan = session.construct
        screws = plan.screws if plan else []
        records = []
        for s in screws:
            f, p = s.safety, s.plan
            fill = f.pedicle_fill_ratio if f else None
            if fill is None:
                fill = s.scores.get("fill_ratio")
            force = s.scores.get("pullout_force_n", s.scores.get("estimated_pullout_force_n"))
            records.append([s.level, s.side, f"{p.outer_diameter:g}×{p.length:g}",
                            f.gr_grade if f else "—", "● " + SAFETY_NAMES[f.status] if f else "—",
                            _num(f.max_breach_mm, 2) if f else "—", _num(s.scores.get("min_clearance_mm"), 2),
                            _num(f.tip_margin_mm) if f else "—",
                            _num(f.entry_obliquity_deg) if f else "—",
                            _num(fill*100) if fill is not None else "—", _num(force)])
        _fill(self.safety_table, records)
        for i, s in enumerate(screws):
            if s.safety:
                for j in (3, 4):
                    self.safety_table.item(i, j).setForeground(QColor(SAFETY_COLORS[s.safety.status]))
                reasons = s.safety.violations + s.safety.missing
                if reasons:
                    self.safety_table.item(i, 4).setToolTip(", ".join(reasons))
        for key, widget in self.counts.items():
            count = sum(1 for s in screws if s.safety and s.safety.status == key)
            widget.setText(f"●   {SAFETY_NAMES[key]}     {count}")
        force_note = "泡沫模型参考值" if session.metadata.get("synthetic") else "模型估算值"
        self.safety_note.setText(
            f"单击行查看沿钉切面。长度单位 mm，拔出力为{force_note} (N)。" if screws
            else "完成规划后，单击螺钉行查看纵切与横切面。")
        names = ("冠状 Cobb", "SVA", "PT", "PI", "SS", "LL", "PI−LL")
        _fill(self.metric_table, [
            [name, r.unit, _num(r.pre), _num(r.post), _num(r.delta), r.reference_note]
            for name, r in zip(names, session.pre_post_rows or [])])
        self.export_metrics.setEnabled(bool(session.pre_post_rows))
        _fill(self.rod_table, [[r.side, " · ".join(r.levels), _num(r.diameter_mm), r.material,
                                _num(r.max_bend_deg), _num(max(r.tulip_offsets_mm.values(), default=None), 2)]
                               for r in plan.rods] if plan else [])
        osteotomies = plan.osteotomies if plan else []
        self.osteotomy.setText("\n".join(f"{o.level}   {o.kind}   目标楔角 {o.target_wedge_deg:g}°"
                                           for o in osteotomies) or "暂无截骨方案")
        self.report_info.setText(plan.metadata.get("report_note", "导出当前方案及评估结果。")
                                 if plan else "请先完成构造规划。")

    @staticmethod
    def write_metrics(path, rows):
        data = pre_post_table_to_dict(rows)
        with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
