from __future__ import annotations

from dataclasses import replace

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QComboBox, QDoubleSpinBox, QHBoxLayout, QWidget

from app import (
    CT_WINDOW_PRESETS, SliceImage, apply_window_level,
    extract_orthogonal_slices, extract_screw_oblique_slices,
)
from .theme import ACCENT, MUTED, label


class WindowControls(QWidget):
    changed = pyqtSignal(float, float)

    def __init__(self):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.preset = QComboBox()
        for key, caption in (("bone", "骨窗"), ("soft_tissue", "软组织窗"), ("spine", "脊柱窗")):
            self.preset.addItem(caption, key)
        self.preset.addItem("自定义", None)
        self.preset.setMinimumWidth(108)
        row.addWidget(self.preset)
        self.wl, self.ww = QDoubleSpinBox(), QDoubleSpinBox()
        for name, spin, low, value in (("WL", self.wl, -10000, 400), ("WW", self.ww, 1, 1800)):
            spin.setRange(low, 65535)
            spin.setDecimals(0)
            spin.setSingleStep(10)
            spin.setValue(value)
            spin.setFixedWidth(88)
            spin.setKeyboardTracking(False)
            row.addWidget(label(name))
            row.addWidget(spin)
            spin.valueChanged.connect(self._edited)
        self.preset.currentIndexChanged.connect(self._preset_changed)

    def _preset_changed(self):
        key = self.preset.currentData()
        if key is None:
            return
        level, width = CT_WINDOW_PRESETS[key]
        for spin, value in ((self.wl, level), (self.ww, width)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self.changed.emit(level, width)

    def _edited(self):
        values = self.wl.value(), self.ww.value()
        key = next((k for k, pair in CT_WINDOW_PRESETS.items() if pair == values), None)
        self.preset.blockSignals(True)
        self.preset.setCurrentIndex(self.preset.findData(key) if key else self.preset.count() - 1)
        self.preset.blockSignals(False)
        self.changed.emit(*values)


def _orientation(direction):
    axis = int(np.argmax(np.abs(direction)))
    return ("LPS" if direction[axis] > 0 else "RAI")[axis]


class SliceView(QWidget):
    """Display a SliceImage with its physical scale, orientation and linked cursor."""
    picked = pyqtSignal(object)
    scrolled = pyqtSignal(object)

    def __init__(self, title, color):
        super().__init__()
        self.title, self.color = title, color
        self.image = None
        self._pixmap = None
        self._scale = 1.
        self._zoom = 1.
        self._screw = None
        self.setMinimumSize(175, 165)
        self.setCursor(Qt.CrossCursor)
        self.setToolTip("单击定位十字线，滚轮逐层浏览切片")

    def set_image(self, title, image: SliceImage, zoom=1., screw=None):
        self.title, self.image, self._zoom, self._screw = title, image, zoom, screw
        data = np.ascontiguousarray(image.display_u8)
        h, w = data.shape
        qim = QImage(data.data, w, h, data.strides[0], QImage.Format_Grayscale8)
        self._pixmap = QPixmap.fromImage(qim.copy())
        self.update()

    def set_window(self, level, width):
        if self.image is not None:
            new = replace(self.image, display_u8=apply_window_level(self.image.hu, level, width),
                          window_level=level, window_width=width)
            self.set_image(self.title, new, self._zoom, self._screw)

    def mousePressEvent(self, event):
        if self.image is None or event.button() != Qt.LeftButton:
            return
        delta = event.localPos() - QPointF(self.width()/2, self.height()/2)
        im = self.image
        self.picked.emit(im.center_lps + (delta.x()*im.u_axis_lps + delta.y()*im.v_axis_lps)
                         * im.spacing_mm / self._scale)

    def wheelEvent(self, event):
        if self.image is not None:
            self.scrolled.emit(self.image.normal_lps * np.sign(event.angleDelta().y()))
            event.accept()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        cx, cy = w / 2., h / 2.
        p.setBrush(QColor("#070d15"))
        p.setPen(QColor("#283a4c"))
        p.drawRoundedRect(QRectF(.5, .5, w-1, h-1), 8, 8)
        im = self.image
        if im is not None:
            ih, iw = im.hu.shape
            self._scale = min((w-52)/iw, (h-60)/ih) * self._zoom
            rw, rh = iw*self._scale, ih*self._scale
            p.save()
            p.setClipRect(QRectF(3, 32, w-6, h-64))
            p.drawPixmap(QRectF(cx-rw/2, cy-rh/2, rw, rh), self._pixmap,
                         QRectF(self._pixmap.rect()))
            # Crosshair leaves the center sample visible.
            for color, width in ((QColor(3, 15, 25, 190), 3.2), (QColor("#5af8ed"), 1.15)):
                p.setPen(QPen(color, width))
                for x0, y0, x1, y1 in ((34, cy, cx-7, cy), (cx+7, cy, w-34, cy),
                                       (cx, 43, cx, cy-7), (cx, cy+7, cx, h-43)):
                    p.drawLine(QPointF(x0, y0), QPointF(x1, y1))
            if self._screw is not None:
                plan = self._screw
                scale = self._scale/im.spacing_mm
                p.setPen(QPen(QColor("#ffd170"), 1.6))
                p.setBrush(Qt.NoBrush)
                radius = plan.outer_diameter * scale / 2
                if abs(im.normal_lps @ plan.axis) > .99:
                    p.drawEllipse(QPointF(cx, cy), radius, radius)
                else:
                    length = plan.length * scale
                    p.drawRoundedRect(QRectF(cx-length/2, cy-radius, length, 2*radius),
                                      radius, radius)
                    p.drawEllipse(QPointF(cx-length/2, cy), 3., 3.)
            p.restore()
            p.setFont(QFont("Segoe UI", 9, QFont.Bold))
            p.setPen(QColor(ACCENT))
            for direction, x, y in ((-im.u_axis_lps, 18, cy), (im.u_axis_lps, w-18, cy),
                                    (-im.v_axis_lps, cx, 37), (im.v_axis_lps, cx, h-20)):
                p.drawText(QRectF(x-10, y-10, 20, 20), Qt.AlignCenter, _orientation(direction))
            p.setFont(QFont("Segoe UI", 9))
            p.setPen(QColor(MUTED))
            window = f"WL {im.window_level:g}   WW {im.window_width:g}"
            if w >= 170 + p.fontMetrics().horizontalAdvance(window):
                p.drawText(QRectF(12, 6, w-26, 24), Qt.AlignRight | Qt.AlignVCenter, window)
            label_mm = 10 if self._scale / im.spacing_mm * 20 > w/4 else 20
            end = 15 + label_mm * self._scale / im.spacing_mm
            p.drawLine(QPointF(15, h-18), QPointF(end, h-18))
            for x in (15, end):
                p.drawLine(QPointF(x, h-21), QPointF(x, h-15))
            p.drawText(QPointF(end+7, h-14), f"{label_mm} mm")
            p.drawText(QRectF(8, h-31, w-22, 24), Qt.AlignRight | Qt.AlignVCenter,
                       f"{im.spacing_mm:.2f} mm/px")
        else:
            p.setPen(QColor("#647b92"))
            p.drawText(self.rect(), Qt.AlignCenter, "等待载入 CT")
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self.color))
        p.drawRoundedRect(QRectF(14, 13, 4, 13), 2, 2)
        p.setFont(QFont("Microsoft YaHei UI", 10, QFont.Bold))
        p.setPen(QColor("#dae8f6"))
        p.drawText(QRectF(26, 7, w-35, 24), Qt.AlignVCenter, self.title)


_TITLES = ("轴位  Axial", "冠状位  Coronal", "矢状位  Sagittal")


class MprPanel:
    """Coordinate three slice widgets in the shared four-view layout."""

    def __init__(self, grid):
        self.views = []
        self.volume = None
        self.plan = None
        self.window = CT_WINDOW_PRESETS["bone"]
        for i, color in enumerate(("#52ceeb", "#a893fa", "#edbb68")):
            view = SliceView(_TITLES[i], color)
            view.picked.connect(self.locate)
            view.scrolled.connect(self._scroll)
            grid.addWidget(view, i//2, i%2)
            self.views.append(view)

    def set_volume(self, volume):
        self.volume = volume
        self.plan = None
        g = volume.geom
        self.center = g.index_to_world((g.size-1)/2)[0]
        extent = np.abs(g.direction) @ ((g.size-1)*g.spacing)
        self.size = max(10., float(max(extent))*1.04)
        self.axial_zoom = self.size / max(10., float(max(extent[:2]))*1.04)
        self.refresh()

    def set_window(self, level, width):
        self.window = level, width
        for view in self.views:
            view.set_window(level, width)

    def _scroll(self, normal):
        self.locate(self.center + normal * min(self.volume.geom.spacing))

    def locate(self, point):
        if self.plan is not None:
            return
        g = self.volume.geom
        index = np.clip(g.world_to_cindex(point), 0, g.size-1)
        self.center = g.index_to_world(index)[0]
        self.refresh()

    def focus(self, plan=None, *, slot=""):
        self.plan = plan
        if plan is not None:
            self.slot = slot or f"{plan.level} {plan.side}"
            self.center = (plan.entry + plan.tip) / 2.
        self.refresh()

    def refresh(self):
        if self.volume is None:
            return
        opts = dict(window_level=self.window[0], window_width=self.window[1])
        step = max(self.size/480, min(self.volume.geom.spacing)*.75)
        orth = extract_orthogonal_slices(self.volume, self.center, size_mm=self.size,
                                         spacing_mm=step, **opts)
        if self.plan is None:
            self.views[0].set_image(_TITLES[0], orth["axial"], self.axial_zoom)
            for i, name in enumerate(("coronal", "sagittal"), 1):
                self.views[i].set_image(_TITLES[i], orth[name])
        else:
            screw = extract_screw_oblique_slices(self.volume, self.plan, **opts)
            self.views[0].set_image(f"定位轴位 · {self.slot}", orth["axial"], self.axial_zoom)
            self.views[1].set_image(f"沿钉纵切面 · {self.slot}", screw["in_plane"], screw=self.plan)
            self.views[2].set_image(f"沿钉横切面 · {self.slot}", screw["cross_section"], 2.3, self.plan)
