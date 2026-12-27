from __future__ import annotations

from math import cos, isfinite, pi, sin
from numbers import Real

import numpy as np

from .screw_geometry import ScrewSpec

SINGLE_PRECISION = 0  # enum in vtk
# Triangle indices for adjacent thread and shaft sections.
triangle_cell = \
    [0, 2, 6, 0, 4, 6, 1, 3, 7, 1, 5, 7,
     0, 1, 5, 0, 4, 5, 2, 3, 7, 2, 6, 7,
     0, 1, 3, 0, 2, 3, 0, 1, 5, 0, 4, 5,
     0, 2, 6, 0, 4, 6, 2, 3, 7, 2, 6, 7,
     1, 5, 0, 3, 7, 0]


class VtkPedicleScrewSource:
    """Generate the parametric screw mesh used by the screw designer."""

    _UPDATE_PARAMS = frozenset({
        "OutputPointsPrecision", "NumberOfInputPorts", "PedicleFileName",
        "Subdivision", "TopR", "Length", "V", "D", "BottomR",
        "Chamfering", "Ascending", "GuideHeight", "PedicleRotateX",
        "PedicleTranslateX", "PedicleTranslateY", "PedicleTranslateZ",
    })

    def __init__(self, legacy_defaults: bool = False):
        self.OutputPointsPrecision = SINGLE_PRECISION
        self.NumberOfInputPorts = 0
        self.PedicleFileName = None  # 椎弓根螺钉的头部STL文件路径

        self.Subdivision = 40  # 每一圈螺纹细分数量
        self.TopR = 3.0  # 圆台顶部半径
        self.Length = 55.0  # 总长度
        self.V = 0.06  # 螺旋线前进速度
        self.D = 0.5  # 螺纹宽度
        self.BottomR = 1.0  # 圆台底部半径
        self.Chamfering = 0.3  # 螺纹倒角
        self.Ascending = 0.3  # 螺栓倒角
        self.GuideHeight = 150.0  # 引导线高度

        self.PedicleRotateX = 180.0 if legacy_defaults else 0.0
        self.PedicleTranslateX = -5.0 if legacy_defaults else 0.0
        self.PedicleTranslateY = 7.0 if legacy_defaults else 0.0
        self.PedicleTranslateZ = 18.0 if legacy_defaults else 0.0
        self.mesh = None

    def __del__(self):
        self.PedicleFileName = None

    @staticmethod
    def _number(param, value):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"{param} must be a finite real number")
        if param == "Subdivision":
            if value < 3 or int(value) != value:
                raise ValueError("Subdivision must be an integer >= 3")
            return int(value)
        if param in ("V", "D", "GuideHeight", "BottomR") and value <= 0:
            raise ValueError(f"{param} must be positive")
        if param == "Length" and value <= 16:
            raise ValueError("Length must exceed 16 mm")
        if param in ("Chamfering", "Ascending") and value < 0:
            raise ValueError(f"{param} must be non-negative")
        return value

    @classmethod
    def from_spec(cls, spec: ScrewSpec, *, subdivision: int = 40,
                  guide_height: float = 150.0) -> "VtkPedicleScrewSource":
        """Configure a zero-transform source. RequestData builds the mesh on demand."""
        spec.validate()
        source = cls(legacy_defaults=False)
        source.Subdivision = cls._number("Subdivision", subdivision)
        source.GuideHeight = cls._number("GuideHeight", guide_height)
        source.Length = cls._number("Length", spec.length_mm)
        source.TopR = spec.outer_diameter_mm / 2.0
        source.BottomR = cls._number("BottomR", spec.inner_diameter_mm / 2.0)
        source.V = spec.pitch_mm / source.Subdivision
        source.Chamfering = min(0.3, source.BottomR * 0.4)
        source.Ascending = min(0.3, spec.pitch_mm * 0.2)
        return source

    def update(self, param, value):
        if not isinstance(param, str) or param not in self._UPDATE_PARAMS:
            raise ValueError(f"Unknown screw parameter: {param!r}")
        if param == "PedicleFileName":
            if value is not None and not isinstance(value, str):
                raise ValueError("PedicleFileName must be a string or None")
        else:
            value = self._number(param, value)
        previous, mesh = getattr(self, param), self.mesh
        setattr(self, param, value)
        try:
            if not self.TopR > self.BottomR > self.Chamfering >= 0:
                raise ValueError("expected TopR > BottomR > Chamfering >= 0")
            if self.Length - 16 < self.V:
                raise ValueError("thread advance exceeds threaded length")
            self.mesh = self.RequestData()
        except Exception:
            setattr(self, param, previous)
            self.mesh = mesh
            raise

    def RequestData(self):
        import pyvista as pv

        Omega = pi * 2 / self.Subdivision  # 角速度
        H = (self.Length - 16) * self.TopR / (self.TopR - self.BottomR)  # 圆锥高度
        number = int(H * (self.TopR - self.BottomR) / (self.V * self.TopR))  # 螺旋线点总数
        begin_t = int(H * self.BottomR / (self.V * self.TopR))  # 螺旋线起始时间（圆台底部）

        # 螺钉 -- 螺纹 -- 四条螺旋线 points
        np_points1 = np.empty([number * 4, 3], dtype=np.double)  # 目前先设置为double
        count = 0
        for i in range(number):
            T = begin_t + i
            x = self.TopR * self.V * T / H * cos(Omega * T)
            y = self.TopR * self.V * T / H * sin(Omega * T)
            z = self.V * T + self.Ascending
            np_points1[count] = [x, y, z]  # PyVista中不建议使用C++中SetValue形式的函数,使用更符合Python思维的语法
            count += 1
            z -= self.D + self.Ascending * 2
            np_points1[count] = [x, y, z]
            count += 1
            if i < self.Subdivision * 2:
                x += self.TopR * cos(Omega * T) * (1 - self.V * T / H) * (i + 1) / (self.Subdivision * 2)
                y += self.TopR * sin(Omega * T) * (1 - self.V * T / H) * (i + 1) / (self.Subdivision * 2)
            else:
                x = self.TopR * cos(Omega * T)
                y = self.TopR * sin(Omega * T)
            z = self.V * T
            np_points1[count] = [x, y, z]
            count += 1
            z -= self.D
            np_points1[count] = [x, y, z]
            count += 1

        # 螺钉 -- 螺纹 -- 螺纹 cells 连接关系设置
        count = 0
        faces1 = np.empty([(number - 1) * 8, 4], dtype=int)
        # ↑在PyVista中定义连接/拓扑结构时，需要在每组数据开头声明本组数所含有顶点数(本项目中为3,即三角形)，故每组数需要多开一个空间
        for i in range(0, (number - 1) * 4, 4):
            for j in range(8):
                triangle = [3,
                            i + triangle_cell[j * 3 + 0],
                            i + triangle_cell[j * 3 + 1],
                            i + triangle_cell[j * 3 + 2]]
                faces1[count] = triangle
                count += 1

        screw_1 = pv.PolyData(np_points1, faces1)

        # 螺钉 -- 圆台
        count = 0
        np_points2 = np.empty([(self.Subdivision + 1) * 4 + 2, 3], dtype=np.double)
        for i in range(self.Subdivision):
            x = self.BottomR * cos(Omega * i)
            y = self.BottomR * sin(Omega * i)
            z = self.V * begin_t - self.Ascending - self.D
            np_points2[count] = [x, y, z]
            count += 1
            x = (self.BottomR - self.Chamfering) * cos(Omega * i)
            y = (self.BottomR - self.Chamfering) * sin(Omega * i)
            z -= self.Chamfering
            np_points2[count] = [x, y, z]
            count += 1
            x = self.TopR * cos(Omega * i)
            y = self.TopR * sin(Omega * i)
            z = self.V * (begin_t + number) + self.Ascending
            np_points2[count] = [x, y, z]
            count += 1
            x = (self.TopR - self.Chamfering) * cos(Omega * i)
            y = (self.TopR - self.Chamfering) * sin(Omega * i)
            z += self.Chamfering
            np_points2[count] = [x, y, z]
            count += 1
        x = self.BottomR * cos(Omega * 0)
        y = self.BottomR * sin(Omega * 0)
        z = self.V * begin_t - self.Ascending - self.D
        np_points2[count] = [x, y, z]
        count += 1
        x = (self.BottomR - self.Chamfering) * cos(Omega * 0)
        y = (self.BottomR - self.Chamfering) * sin(Omega * 0)
        z -= self.Ascending
        np_points2[count] = [x, y, z]
        count += 1
        x = self.TopR * cos(Omega * 0)
        y = self.TopR * sin(Omega * 0)
        z = self.V * (begin_t + number) + self.Ascending
        np_points2[count] = [x, y, z]
        count += 1
        x = (self.TopR - self.Chamfering) * cos(Omega * 0)
        y = (self.TopR - self.Chamfering) * sin(Omega * 0)
        z += self.Chamfering
        np_points2[count] = [x, y, z]
        count += 1
        np_points2[count] = [0, 0, self.V * begin_t - self.Ascending - self.Chamfering - self.D]
        count += 1
        np_points2[count] = [0, 0, self.V * (begin_t + number) + self.Ascending + self.Chamfering]
        count += 1

        count = 0
        faces2 = np.empty([self.Subdivision * 8 + 2, 4], dtype=int)
        for j in range(8, 10):
            faces2[count] = [3,
                             triangle_cell[j * 3 + 0],
                             triangle_cell[j * 3 + 1],
                             triangle_cell[j * 3 + 2]]
            count += 1
        for i in range(self.Subdivision):
            offset = i * 4
            for j in range(10, 16):
                faces2[count] = [3,
                                 offset + triangle_cell[j * 3 + 0],
                                 offset + triangle_cell[j * 3 + 1],
                                 offset + triangle_cell[j * 3 + 2]]
                count += 1
            faces2[count] = [3,
                             offset + triangle_cell[16 * 3 + 0],
                             offset + triangle_cell[16 * 3 + 1],
                             (self.Subdivision + 1) * 4]
            count += 1
            faces2[count] = [3,
                             offset + triangle_cell[17 * 3 + 0],
                             offset + triangle_cell[17 * 3 + 1],
                             (self.Subdivision + 1) * 4 + 1]
            count += 1
        screw_2 = pv.PolyData(np_points2, faces2)
        screw = screw_1.merge(screw_2)
        self.mesh = screw
        return screw
