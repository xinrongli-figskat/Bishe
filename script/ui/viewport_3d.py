from __future__ import annotations

import os

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import (
    QColor, QFont, QOffscreenSurface, QOpenGLContext, QPainter, QPen, QSurfaceFormat,
)
from PyQt5.QtWidgets import QApplication, QFrame, QHBoxLayout, QVBoxLayout, QWidget

from implant_lib import VtkPedicleScrewSource
from planning.coords import Volume
from planning.trajectory import axial_frame
from .theme import MUTED, SAFETY_COLORS, button, label


def _can_render():
    if (QApplication.platformName() in ("offscreen", "minimal", "minimalegl")
            or os.environ.get("QT_QPA_PLATFORM", "").split(":")[0] in ("offscreen", "minimal")):
        return False
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.OpenGL)
    fmt.setVersion(3, 2)
    ctx = QOpenGLContext()
    ctx.setFormat(fmt)
    if not ctx.create() or ctx.isOpenGLES() or ctx.format().version() < (3, 2):
        return False
    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    try:
        return surface.isValid() and ctx.makeCurrent(surface)
    finally:
        ctx.doneCurrent()
        surface.destroy()


def bone_surface(mask):
    """Extract on a reduced index grid, then apply the complete CT direction matrix."""
    import pyvista as pv

    volume = Volume.from_sitk(mask)
    g = volume.geom
    stride = np.maximum(1, np.ceil(g.size/220).astype(int))
    data = volume.array[::stride[2], ::stride[1], ::stride[0]]
    if not data.any():
        raise ValueError("降采样后掩膜为空")
    data = np.pad(data, 1)
    grid = pv.ImageData(dimensions=data.shape[::-1])
    grid.point_data["mask"] = np.ascontiguousarray(data).ravel()
    surface = grid.contour([.5], scalars="mask", method="flying_edges", compute_scalars=False)
    surface.points = g.index_to_world((surface.points - 1.) * stride)
    return surface


def screw_mesh(candidate):
    """Map the source's wide end to entry and narrow end to tip in LPS.

    The legacy source emits an uncentered threaded body. Fit its axial
    extent to the planned length for display without changing radial dimensions.
    """
    plan = candidate.plan
    mesh = VtkPedicleScrewSource.from_spec(candidate.spec, subdivision=24).RequestData()
    x, y, z = np.asarray(mesh.points).T
    distance = (z.max() - z) * (plan.length / np.ptp(z))
    up, lateral = axial_frame(plan.axis)
    mesh.points = (plan.entry + x[:, None] * up - y[:, None] * lateral
                   + distance[:, None] * plan.axis)
    return mesh


def rod_mesh(rod):
    import pyvista as pv

    return pv.lines_from_points(rod.control_points_lps).tube(radius=rod.diameter_mm/2, n_sides=20)


def _color(screw):
    return SAFETY_COLORS[screw.safety.status] if screw.safety else MUTED


class _Projection(QWidget):
    """A labeled, non-GL schematic in the fallback panel, based on actual LPS points."""

    def __init__(self, reason):
        super().__init__()
        self.reason = reason
        self.plan = None

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.setBrush(QColor("#0d1825"))
        p.setPen(QColor("#2a3e50"))
        p.drawRoundedRect(QRectF(.5, .5, w-1, h-1), 8, 8)
        p.setPen(QColor(MUTED))
        p.setFont(QFont("Microsoft YaHei UI", 9))
        p.drawText(QRectF(0, 6, w-14, 25), Qt.AlignVCenter | Qt.AlignRight, self.reason)
        p.drawText(QRectF(0, h-32, w, 26), Qt.AlignCenter, "二维示意  ·  3D 渲染已停用")
        if self.plan is None or not self.plan.screws:
            p.drawText(self.rect(), Qt.AlignCenter, "暂无构造")
            return
        # Oblique orthographic projection. Draw rods and screw axes only.
        matrix = np.array([[.86, -.51, 0.], [.15, .25, -.96]])
        corners = np.stack([point for s in self.plan.screws
                            for point in (s.resolved_tulip_center_lps(), s.plan.tip)]) @ matrix.T
        center = (corners.max(axis=0) + corners.min(axis=0)) / 2.
        scale = min((w-110)/max(1., np.ptp(corners[:, 0])),
                    (h-115)/max(1., np.ptp(corners[:, 1])))

        def project(point):
            x, y = (matrix @ point - center)*scale
            return QPointF(w/2. + x, h/2. + y)

        p.setPen(QPen(QColor("#1a2b3b"), 1))
        for x in range(20, w-15, 24):
            for y in range(48, h-38, 24):
                p.drawPoint(x, y)
        for rod in self.plan.rods:
            points = rod.control_points_lps
            for a, b in zip(points, points[1:]):
                p.setPen(QPen(QColor("#6a91af"), max(3., rod.diameter_mm*scale), Qt.SolidLine, Qt.RoundCap))
                p.drawLine(project(a), project(b))
                p.setPen(QPen(QColor("#bad4e3"), 1.5))
                p.drawLine(project(a), project(b))
        for screw in self.plan.screws:
            a = project(screw.resolved_tulip_center_lps())
            b = project(screw.plan.tip)
            color = QColor(_color(screw))
            p.setPen(QPen(color, max(3., 2.6*scale), Qt.SolidLine, Qt.RoundCap))
            p.drawLine(a, b)
            p.setPen(QPen(color.darker(170), 1.3))
            for t in np.arange(.4, .97, .09):
                pos = a * (1.-t) + b*t
                p.drawLine(pos+QPointF(0,-3), pos+QPointF(2,3))
            p.setBrush(QColor("#12283a"))
            p.setPen(QPen(color, 2))
            p.drawEllipse(a, 6., 6.)
            p.setPen(QColor("#b4ccdf"))
            if screw.side == "R":
                p.drawText(QRectF(10, a.y()-12, max(25., a.x()-28), 24),
                           Qt.AlignRight | Qt.AlignVCenter, screw.level + "  R")
            else:
                p.drawText(QPointF(b.x()+14, b.y()+5), "L  " + screw.level)


class Viewport3D(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(175, 165)
        self.plotter = None
        self._mask = self._surface = None
        self.layout3d = QVBoxLayout(self)
        self.layout3d.setContentsMargins(0, 0, 0, 0)
        self.layout3d.setSpacing(0)
        # A separate Qt title strip stays visible above the native VTK window at any DPI.
        bar = QFrame()
        bar.setFixedHeight(36)
        bar.setStyleSheet("QFrame {background:#070d15; border:none;}")
        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 2, 8, 0)
        row.setSpacing(8)
        marker = QFrame()
        marker.setFixedSize(4, 13)
        marker.setStyleSheet("background:#45d4c5; border-radius:2px;")
        row.addWidget(marker)
        self.title = label("3D / LPS", "")
        self.title.setStyleSheet("color:#dae8f6; font-weight:bold; font-size:13px;")
        row.addWidget(self.title)
        row.addStretch()
        self.reset_button = button("重置视角", "sync-alt", role="link", tip="恢复默认 3D 方向和缩放")
        self.reset_button.setStyleSheet("min-height:22px; padding:0 4px; font-size:12px;")
        self.reset_button.clicked.connect(self.reset_view)
        row.addWidget(self.reset_button)
        self.layout3d.addWidget(bar)
        try:
            if _can_render():
                from pyvistaqt import QtInteractor

                self.plotter = QtInteractor(self, auto_update=False, multi_samples=0)
                self.plotter.set_background("#0b1521")
                self.layout3d.addWidget(self.plotter.interactor)
        except Exception:
            self._close_plotter()
        if self.plotter is None:
            reason = "离屏模式" if QApplication.platformName() == "offscreen" else "OpenGL 不可用"
            self._fallback(reason)

    def _fallback(self, reason):
        self._close_plotter()
        self.title.setText("构造投影 / LPS")
        self.reset_button.hide()
        self.placeholder = _Projection(reason)
        self.layout3d.addWidget(self.placeholder)

    def _close_plotter(self):
        if self.plotter is not None:
            self.plotter.close()
            self.plotter = None

    def display(self, mask, construct, *, new_case=False):
        if self.plotter is not None:
            try:
                self._render(mask, construct, new_case=new_case)
                return
            except Exception as exc:
                self._fallback("3D 不可用 · " + type(exc).__name__)
        self.placeholder.plan = construct
        self.placeholder.update()

    def reset_view(self):
        if self.plotter is not None:
            # Look from the anterior oblique side so the rods sit behind the shafts.
            self.plotter.view_vector((.78, -1., .64), viewup=(0., 0., 1.))

    def _render(self, mask, construct, *, new_case=False):
        plot = self.plotter
        initialize = new_case or mask is not self._mask
        self.title.setText("3D / LPS" if mask is not None else "3D / 无掩膜")
        plot.clear()
        if initialize:
            self._surface = bone_surface(mask) if mask is not None else None
            self._mask = mask
        if self._surface is not None:
            plot.add_mesh(self._surface, color="#d3dae6", opacity=.35,
                          smooth_shading=True, show_scalar_bar=False, render=False, reset_camera=False)
        if construct is not None:
            for screw in construct.screws:
                if screw.spec is not None:
                    plot.add_mesh(screw_mesh(screw), color=_color(screw), render=False, reset_camera=False)
            for rod in construct.rods:
                plot.add_mesh(rod_mesh(rod), color="#92c3fc", smooth_shading=True,
                              render=False, reset_camera=False)
        if initialize:
            self.reset_view()
        else:
            plot.reset_camera_clipping_range()
            plot.render()

    def shutdown(self):
        self._close_plotter()
