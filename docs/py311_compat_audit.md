# PlanningSystem22 的 Python 3.11 兼容性审计

**结论**　可以先在独立环境验证无界面规划和力学评分。原桌面入口会拒绝 3.11，单靠安装依赖无法启动。复核子进程、Qt 插件、选点接口及 HU 曲线的 JIT 编译都要单独验收。

- 审计日期为 2026-12-25。仓库为 `main`，HEAD 为 `a33a018cb528d76a6ef41518c86cff62752fc06b`（`v1.12.0`）。行号取自工作树，包含原有的 `script/funcs/imageView_page.py` 未暂存差异。
- 旧版仍通过 `py39.bat` + `runtime/` 运行，新版目标环境为独立 `.venv-py311`。新环境不继承仓库根的 `site-packages/`、`python39._pth` 或旧 Qt 插件目录。
- [M0 基线](m0_baseline.json)记录了旧版 115 项通过、0 项失败。本次只做静态审计，未安装依赖、创建环境、启动 GUI 或运行 3.11 测试。所有版本区间均为迁移建议。
- 下文代码位置均相对 `script/`，另有说明的除外。仅新增本报告和[根目录 pyproject.toml](../pyproject.toml)。

## 三个重点依赖的调用链

| 依赖 | 独立规划和力学评分 | 当前桌面与工具 | 迁移决定 |
| --- | --- | --- | --- |
| `numba` | 无直接导入。独立轨迹使用 NumPy | GUI 顶层强制导入，计算 HU 曲线时实际执行 JIT | 放入 `ui`，不放入内核或 FEA |
| `llvmlite` | 没有静态导入或业务 API 调用 | Numba 的间接依赖。旧自检主动导入 | 交由 Numba 解析兼容版本 |
| `PySimpleGUI` | 无引用 | 两个独立 PKL 工具与旧自检使用。未发现主界面导入这两个工具 | 保留旧环境用途，四个新分组均不引入 |

**Numba**　`main.py:30` → `funcs/mainWindow.py:13,28` → `funcs/imageView_page.py:36` 的 `from numba import jit`。因此关闭图表也无法绕过导入。实际执行路径如下。

1. `funcs/imageView_page.py:1200–1202,1307–1308` 的 `computeResult` 默认开启 `compute_graph`，调用 `calculateGraph`。
2. 同文件第 1319–1334 行启动并等待 `WorkerThread`。第 1321–1323 行的直接调用已注释。第 1816、1824–1830 行的线程仍会调用第 1734–1739 行以 `@jit(nopython=True, cache=True)` 装饰的 `calculateGraphJIT`。
3. `planning/trajectory_mesh.py:94` 调用 `planning/trajectory.py:160–183` 的 NumPy 实现 `legacy_profile`。`tests/test_trajectory.py:58–69` 比较的是 `tests/reference_legacy.py:1–6` 去掉装饰器的参考实现。M0 结果没有证明实际 JIT 可以编译。
4. `tools/check_env.py:47,149–153,171–175` 还会导入 Numba 并检查旧版 NumPy 限制。

**llvmlite**　全树仅在 `tools/check_env.py:48` 的版本表中出现。第 149–153 行遍历该表，调用 `importlib.import_module(name)`。0.39.1 是这里的旧版期望值。

**PySimpleGUI**　`funcs/gen_pickle.py:6` 导入，`sg.*` 在第 7、10–12、14–15、17、19–20、22、25–26、28、50、91、95、99、103、111 行使用。第 28 行创建窗口，第 36–39 行进入事件循环。`funcs/load_pickle.py:2–3` 导入并弹出文件选择框。`tools/check_env.py:62,149–153` 用于自检。仓库根另有 `gen_pickle.py:6`，不计入下方扫描统计。

## 阻断项和升级风险

### 启动、解释器和二进制依赖

| 优先级 | 位置 | 影响与后续处理 |
| --- | --- | --- |
| 阻断 | `main.py:14–20` | `sys.version_info[:2] != (3, 9)` 时执行 `sys.exit(1)`。在后续迁移中按环境区分旧版和新版入口。 |
| 阻断 | `main.py:21–27` | 强制把旧 `site-packages` 插入搜索路径，并尝试设置旧 `QT_QPA_PLATFORM_PLUGIN_PATH`。只删除版本判断仍有 cp39 扩展加载失败或 Qt 插件混用风险。新版只使用虚拟环境的扩展和插件，保留必要的业务包路径。 |
| 高 | `funcs/screw_review_panel.py:294–299` | `QProcess` 在项目根固定启动 `runtime/python.exe -B -m planning.screw_review`。主进程升级后仍会跨环境运行。后续改为跟随当前解释器，并验证子进程能从根目录找到 `planning`。 |
| 阻断 GUI | `funcs/imageView_page.py:36,1734`，`tools/check_env.py:46–48` | [Numba 支持矩阵](https://numba.readthedocs.io/en/stable/user/installing.html#version-support-information)给出的 0.56.4 要求 Python <3.11、NumPy <1.24 和 llvmlite 0.39.x。3.11 可从 Numba 0.61.2 验证，该版本对应 llvmlite 0.44.x，兼容 NumPy 1.26 和 2.0–2.2。实际组合随解析结果复核。 |
| 自检误报 | `tools/check_env.py:39–40,44–67,110–126,136–144,147–175,184–192,210–213` | 旧自检要求 3.9、旧路径、特定版本前缀和 cp39 标签，还会标注其他版本的缓存。保留给旧版，另验新版解释器、包来源、Qt 路径及 `pip check`。 |

桌面主题通过 `main.py:35,37,42` 的 `qdarktheme` 加载。发行包 [pyqtdarktheme 2.1.0](https://pypi.org/project/pyqtdarktheme/2.1.0/) 声明 Python <3.12。项目的 `requires-python = ">=3.11"` 是下限，当前 `ui` 组合只面向 3.11。若要支持 3.12 以上，先验证主题替代方案。

### Python、NumPy、DICOM 和绘图

| 风险 | 本地证据 | 判断与处理建议 |
| --- | --- | --- |
| Matplotlib 版本可导致 GUI 导入失败 | `funcs/mainWindow.py:7,9` → `funcs/qt_objects.py:12` 或 `funcs/data_load_page.py:25` → `funcs/helpers.py:2,76` | 顶层导入 `matplotlib.cm.get_cmap`，即便只需要文件路径工具也会执行。该 API 在 [3.9.0 移除](https://matplotlib.org/3.9.0/api/prev_api_changes/api_changes_3.9.0.html)、[3.9.1 恢复](https://discourse.matplotlib.org/t/matplotlib-announce-ann-matplotlib-3-9-1/24539)，又在 [3.11 移除](https://matplotlib.org/stable/api/prev_api_changes/api_changes_3.11.0.html#matplotlib-cm-get-cmap)。暂避这些版本，后续换用 `matplotlib.colormaps.get_cmap`。 |
| NumPy 调试分支会失败 | `funcs/sitk2vtk.py:14,26–28` 和 `planning/_sitk2vtk.py:14,26–28` | 两处 `i2.tostring()` 在 [NumPy 2.3](https://numpy.org/doc/2.3/release/2.3.0-notes.html) 已移除。仅 `debugOn=True` 触发，默认关闭。后续换为 `i2.tobytes()`。 |
| NumPy 2 数值差异待验证 | `planning/anatomy/voxelize.py:26`、`planning/anatomy/frames.py:60`、`funcs/biomechanics/hu_mechanical_score.py:143–144,379`、`funcs/imageView_page.py:1746–1752,1768–1771` | [NumPy 2 迁移指南](https://numpy.org/doc/2.0/numpy_2_0_migration_guide.html)说明了 Windows 64 位默认整数宽度和混合类型提升的变化。复测体素边界、网格尺寸及 HU 累加。JIT 显式使用 int32，独立实现使用截断和加权 `bincount`，比较时应包含负值、非整数与空分箱。 |
| pydicom 3 弃用，4.0 预期移除 | `tests/test_batch_export.py:138,143,155` | 合成 DICOM 测试设置 `is_little_endian`、`is_implicit_VR`，传入 `write_like_original=False`。按 [pydicom 3.0 说明](https://pydicom.github.io/pydicom/stable/release_notes/index.html)保留已设置的 `TransferSyntaxUID` 并改用 `enforce_file_format=True`。当前未改测试。 |

- **Python 3.11**　未发现语法阻断或 `inspect.getargspec`、`collections.Mapping` 等旧调用。核查了 28 个数据类，未见明显的[不可哈希字段默认值](https://docs.python.org/3.11/library/dataclasses.html#mutable-default-values)问题，`funcs/ai/config.py:488–525` 使用 `default_factory`。运行时装饰器和二进制扩展仍需在目标解释器验证。
- **NumPy**　未命中 `np.int`、`np.float`、`np.bool`、`np.object`、`np.str`、`np.complex` 等旧别名或 `np.array(..., copy=False)`。范围计算使用 `np.ptp`（如 `planning/pose_recovery.py:45,56,65`）。两处 [`np.linalg.solve`](https://numpy.org/doc/2.0/reference/generated/numpy.linalg.solve.html) 的右端分别为三维坐标向量和 3×N 矩阵（`funcs/ai/utils.py:129–132`、`funcs/biomechanics/hu_mechanical_score.py:98`），未发现批量向量维度歧义。
- **DICOM**　未发现业务链使用 `read_file`、`write_file`、`read_dicomdir` 或旧像素处理模块。`planning/batch_inputs.py:12–14,138–144,154–182` 使用 [`dcmread`](https://pydicom.github.io/pydicom/stable/reference/generated/pydicom.filereader.dcmread.html) 读取指定元数据，SimpleITK 负责像素。`funcs/data_load_page.py:23–29,229,258` 和 `funcs/gen_pickle.py:3,55,80` 同样使用 `dcmread`。GUI 设置进程级 `reading_validation_mode = IGNORE`，应比较 GUI 与批处理对异常元数据的行为。
- **无界面绘图**　`planning/demo_phantom.py:24–26`、`planning/public_trial.py:72–74`、`planning/regression.py:131–133` 和 `planning/screw_review.py:82–83` 采用 Agg。未见这些路径依赖上述 `cm.get_cmap` 导入。

### 三维交互与历史文件

1. **选点接口有明确风险。** `funcs/imageView_page.py:1363–1367` 调用 `enable_surface_picking`。[PyVista 0.42.3 源码](https://github.com/pyvista/pyvista/blob/v0.42.3/pyvista/plotting/picking.py#L831-L850) 将它标为旧别名。在 [0.44.2](https://github.com/pyvista/pyvista/blob/v0.44.2/pyvista/plotting/picking.py) 和 [0.46.4](https://github.com/pyvista/pyvista/blob/v0.46.4/pyvista/plotting/picking.py) 的拾取模块中未找到这个方法。目标范围包含这两个版本，迁移 GUI 时需切换到 [`enable_surface_point_picking`](https://docs.pyvista.org/api/plotting/_autosummary/pyvista.plotter.enable_surface_point_picking)，检查左键回调、物理坐标和取消选点。
2. **内外判定影响结果。** `planning/trajectory_mesh.py:73–86`、`funcs/imageView_page.py:1205–1212,1231,1509`、`funcs/ai/geometry.py:753–759` 使用 [`select_enclosed_points`](https://docs.pyvista.org/api/core/_autosummary/pyvista.datasetfilters.select_enclosed_points)。PyVista 0.47 起弃用并提示可能误判。先限制到 <0.47，仍应在闭合、开放及边界体模上对照 `inside_out`、容差、掩膜和 HU，尤其注意 AI 异常时返回 False。
3. **其他 API 和顺序变化。** `planning/anatomy/voxelize.py:73`、`funcs/thresholdSegmentationEditor.py:143`、`funcs/biomechanics/fea_mesh/stl_repair.py:172` 的 [`connectivity(largest=True)`](https://docs.pyvista.org/api/core/_autosummary/pyvista.datasetfilters.connectivity) 自 0.43 弃用，建议使用 `extraction_mode="largest"`。`funcs/helpers.py:83` 的旧工具命名空间可改为 [`pv.get_array`](https://docs.pyvista.org/api/utilities/_autosummary/pyvista.get_array)。`planning/trajectory_mesh.py:34–35` 优先使用 `ImageData`，`UniformGrid` 仅是回退。`screwDesigner/screwSource.py:178` 合并网格，需检查 [VTK 9.5 前后的合并顺序](https://docs.pyvista.org/api/core/_autosummary/pyvista.polydatafilters.merge)，比较几何和属性对应关系。
4. **历史 PKL 必须实测。** `funcs/gen_pickle.py:109` 序列化影像和网格。`funcs/imageView_page.py:312`、`planning/run_grid.py:29`、`planning/compare_gui_log.py:79`、`planning/regression.py:188`、`planning/trajectory_optimizer.py:409` 都有反序列化路径。含 PyVista 实例的旧档可能在加载时就需要 `viewer3d`。用可信的合成旧档验证方向、间距、网格、标量数组和轨迹，避免把成功导入模块当作文件兼容的证据。

## 依赖分组与建议版本

按功能将规划、力学、批处理和无界面报告合为基础环境。项目没有 `implant_lib/` 目录，也没找到同名导入。现有参数化螺钉实现在 `screwDesigner/screwSource.py:1–2,89,170,178`，使用 PyVista 和 NumPy，不能据此推断存在另一个植入物库。

| 安装范围 | 建议声明 | 依据 |
| --- | --- | --- |
| 内核 | `numpy>=1.26,<2.3`、`SimpleITK>=2.3,<3` | 体数据、分区和采样，见 `planning/feature_pipeline.py:5–6`。首次对照可先选 NumPy 1.26，再测 2.2。 |
| 内核 | `scipy>=1.11,<2` | 按迁移要求纳入。当前树无直接导入，M0 也未安装，不计为旧版运行所需。 |
| 内核 | `pydicom>=3,<4`、`matplotlib>=3.8,!=3.9.0,<3.11` | 对应 DICOM 批处理和无界面报告，暂避上文已知移除项。 |
| 内核 | `vtk>=9.3,!=9.4.0,!=9.4.1,<9.6` | `funcs/biomechanics/hu_mechanical_score.py:14` 无条件导入，另有 `planning/anatomy/voxelize.py:18–19` 和 `planning/pose_recovery.py:24–25`。`vtkmodules` 由同一发行包提供。排除项与上限参考 [PyVista 0.46.4 声明](https://github.com/pyvista/pyvista/blob/v0.46.4/pyproject.toml#L19-L27)。 |
| `ui` | `PyQt5>=5.15,<6`、`pyvistaqt>=0.11,<1`、`pyqtdarktheme>=2,<3`、`QtAwesome>=1.3,<2`、`numba>=0.61.2,<1` | Qt 主窗、3D 嵌入、主题、图标和 HU 曲线。完整桌面应同时选择 `viewer3d` 以应用项目的 PyVista 范围。 |
| `viewer3d` | `pyvista>=0.44,<0.47` | 无界面网格轨迹、旧 AI、螺钉生成和完整测试也会用到。例如 `planning/trajectory_mesh.py:22–24` 延迟导入，`funcs/ai/inference.py:11` 顶层导入。 |
| `fea` | `gmsh>=4.12,<5` | `funcs/biomechanics/fea_mesh/stl_to_abaqus_mesh.py:131–139` 函数内导入，缺失时返回提示。STL 修复若要使用 `stl_repair.py:156–160` 的 PyVista 兜底，再选 `viewer3d`。 |
| `dev` | `pytest>=8,<10` | 供按用例回归使用。仓库自带的 `tests/run_tests.py` 本身不依赖 pytest。 |

`screwDesigner/screwDesignerDialog.py:214–222` 在 `genScrewUsingCadQuery` 内部导入 `cadquery` 和 `cq_warehouse.thread`。第 35 行调用已注释，未找到其他活动调用。两个包都不加入现阶段安装集。其他未声明项还包括独立工具的 PySimpleGUI、由 Numba 解析的 llvmlite 以及仅在旧自检出现的间接依赖。

### 包结构和验证顺序

- 根项目版本沿用 HEAD 标签 `v1.12.0`。参考 [PyPA 元数据说明](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)和[项目调研指定提交中的构建配置](https://github.com/grotyx/pedicle-screw-simulator/blob/91322dcc69a0be8d680ad1f721f6375ebfed0c88/pyproject.toml)，采用 setuptools 与 PEP 621。显式声明 `script/` 下 8 个包，包含 `planning/features_params.json` 和 `planning/lasso_model.example.json`。不自动收集数据、备份、旧依赖或测试。桌面图标和启动脚本仍依赖源码目录。
- 本次用 `tomllib` 和 `packaging` 检查 TOML、Python 版本限制及 15 条需求表达式（含构建依赖），核对包目录和两个资源文件。未执行网络依赖求解、安装或构建。区间没有锁死具体发行版。
- **后续验证**先在全新 64 位 Python 3.11 环境中检查基础导入和库来源，再加 `viewer3d,dev` 做全量回归。`tests/test_optimization_validation.py:11–19` 用到仓库根验证脚本及真实 PyVista，`tests/test_trajectory.py:15–25` 的替身无法覆盖全套测试。以下命令供下一阶段在已创建的 `.venv-py311` 中、从仓库根执行。

```powershell
.\.venv-py311\Scripts\python.exe -m pip install -e ".[viewer3d,dev]"
.\.venv-py311\Scripts\python.exe -m pip check
.\.venv-py311\Scripts\python.exe -B script\tests\run_tests.py
```

回归先逐项对照 M0 的 115 个用例和参数指纹。再单独验证 `ui,viewer3d` 的入口、Qt 插件、拾取、JIT、复核子进程以及 `fea` 的网格导出。新版入口适配前不以旧启动器判断新版结果。

## 扫描范围与导入证据

通过独立的 CPython 3.13.3 标准库解析源码，使用 `ast.parse(feature_version=(3, 11))` 做[目标语法近似检查](https://docs.python.org/3.13/library/ast.html#ast.parse)。在目录遍历时排除 `_phase0_backup/` 和字节码缓存。对 118 份 Python 源文件逐一解析，0 份语法失败。91 个文件含第三方静态导入，共 245 处、16 个顶层导入名。按导入语句和顶层名计数，同一条 `from` 导入多个成员只计一次。下表每个包后的数字是引用它的文件数，同一文件可以引用多个包。

| 源码范围 | 文件数 | 顶层导入名与文件数 |
| --- | ---: | --- |
| `planning/` | 38 | `numpy` × 27、`SimpleITK` × 16、`pydicom` × 1、`matplotlib` × 4、`vtk` × 4、`pyvista` × 2 |
| `funcs/biomechanics/` 主目录 | 5 | `numpy` × 1、`SimpleITK` × 1、`vtk` × 1 |
| `funcs/biomechanics/fea_mesh/` | 4 | `numpy` × 1、`vtk` × 2、`vtkmodules` × 2、`pyvista` × 1、`gmsh` × 1 |
| `funcs/fea/` | 7 | `numpy` × 1 |
| `funcs/ai/` | 8 | `numpy` × 5、`SimpleITK` × 1、`vtkmodules` × 1、`pyvista` × 3 |
| `main.py` 与 `funcs/` 顶层其余文件 | 21 | `numpy` × 7、`SimpleITK` × 5、`pydicom` × 1、`matplotlib` × 1、`vtk` × 3、`vtkmodules` × 3、`pyvista` × 7、`PyQt5` × 16、`pyvistaqt` × 3、`qdarktheme` × 1、`qtawesome` × 5、`numba` × 1 |
| `screwDesigner/` | 2 | `numpy` × 1、`pyvista` × 2、`PyQt5` × 1、`pyvistaqt` × 1、`qtawesome` × 1、`cadquery` × 1、`cq_warehouse` × 1 |
| `funcs/{gen,load}_pickle.py` | 2 | `SimpleITK` × 1、`pydicom` × 1、`pyvista` × 1、`PySimpleGUI` × 2 |
| `tests/` | 30 | `numpy` × 27、`SimpleITK` × 11、`pydicom` × 1、`vtk` × 3、`pyvista` × 3、`PyQt5` × 1 |
| `tools/`（静态） | 1 | `numpy` × 1、`numba` × 1 |

另检查了动态导入与文件加载。`tools/check_env.py:44–67,149–153` 对 21 项执行环境探测，其中 8 个顶层名只以字符串出现，即 `llvmlite`（48）、`scooby`（56）、`qtpy`（58）、`PIL`（61，Pillow）、`packaging`（63）、`dateutil`（64，python-dateutil）、`kiwisolver`（65）、`pyparsing`（66）。其余已解析的动态目标为本项目模块或测试。字符串探测不纳入 245 处静态导入计数。外部命令如 `planning/public_archive.py:47` 的 `curl.exe` 也不属于 Python 包。

<details>
<summary>展开全部第三方静态导入位置（文件名后为语句起始行）</summary>

- **numpy**（71 个文件，71 处） `funcs/ai/geometry.py:9`、`funcs/ai/optimizer.py:10`、`funcs/ai/predictor.py:9`、`funcs/ai/scorer.py:10`、`funcs/ai/utils.py:9`、`funcs/biomechanics/fea_mesh/screw_simplified.py:36`、`funcs/biomechanics/hu_mechanical_score.py:13`、`funcs/fea/fea_preprocess_exporter.py:264`、`funcs/helpers.py:3`、`funcs/imageView_page.py:13`、`funcs/optimization_panel.py:6`、`funcs/result_page.py:8`、`funcs/review_inputs.py:6`、`funcs/screw_review_panel.py:5`、`funcs/screwController.py:2`、`planning/anatomy/body.py:9`、`planning/anatomy/distance_fields.py:17`、`planning/anatomy/frames.py:15`、`planning/anatomy/initial_support.py:2`、`planning/anatomy/pedicle.py:27`、`planning/anatomy/safety.py:20`、`planning/anatomy/voxelize.py:13`、`planning/batch_inputs.py:11`、`planning/calibration.py:5`、`planning/coords.py:19`、`planning/demo_phantom.py:19`、`planning/feature_pipeline.py:5`、`planning/features.py:19`、`planning/image_io.py:7`、`planning/landmarks.py:15`、`planning/plan.py:16`、`planning/pose_recovery.py:2`、`planning/public_reference.py:2`、`planning/public_trial.py:6`、`planning/region_export.py:7`、`planning/regression.py:29`、`planning/review_reference.py:11`、`planning/screw_review.py:12`、`planning/screw_sampling.py:24`、`planning/trajectory.py:31`、`planning/trajectory_mesh.py:16`、`planning/trajectory_optimizer.py:23`、`screwDesigner/screwSource.py:2`、`tests/_stub_pyvista.py:4`、`tests/phantoms.py:7`、`tests/reference_legacy.py:4`、`tests/test_anatomy.py:5`、`tests/test_axis_convergence.py:3`、`tests/test_batch_export.py:9`、`tests/test_coords.py:3`、`tests/test_features_body.py:2`、`tests/test_features_density.py:6`、`tests/test_features_geometry.py:6`、`tests/test_features_pipeline.py:8`、`tests/test_features_zones.py:3`、`tests/test_initial_support.py:2`、`tests/test_landmarks.py:5`、`tests/test_localization_review.py:1`、`tests/test_optimization_validation.py:6`、`tests/test_pedicle_width.py:5`、`tests/test_pipeline.py:8`、`tests/test_public_ct.py:2`、`tests/test_review_inputs.py:5`、`tests/test_risk_model.py:8`、`tests/test_screw_review.py:6`、`tests/test_screw_sampling.py:5`、`tests/test_six_constraints.py:3`、`tests/test_trajectory.py:8`、`tests/test_trajectory_optimizer.py:9`、`tests/verify_optimization_gui.py:7`、`tools/check_env.py:172`
- **SimpleITK**（35 个文件，36 处） `funcs/ai/utils.py:10`、`funcs/biomechanics/hu_mechanical_score.py:33`、`funcs/data_load_page.py:21`、`funcs/gen_pickle.py:2`、`funcs/imageView_page.py:19`、`funcs/optimization_panel.py:7`、`funcs/screw_review_panel.py:6`、`funcs/sitk2vtk.py:9`、`planning/_sitk2vtk.py:9`、`planning/anatomy/body.py:10`、`planning/anatomy/distance_fields.py:18`、`planning/anatomy/frames.py:16`、`planning/anatomy/pedicle.py:28`、`planning/anatomy/voxelize.py:14`、`planning/batch_inputs.py:13`、`planning/coords.py:22`、`planning/demo_phantom.py:20`、`planning/feature_pipeline.py:6`、`planning/features.py:314`、`planning/image_io.py:8`、`planning/public_reference.py:3`、`planning/public_trial.py:7`、`planning/region_export.py:8`、`planning/review_reference.py:12`、`tests/phantoms.py:8`、`tests/test_batch_export.py:10`、`tests/test_coords.py:4`、`tests/test_features_body.py:3`、`tests/test_features_pipeline.py:9`、`tests/test_features_zones.py:4`、`tests/test_initial_support.py:3`、`tests/test_public_ct.py:3`、`tests/test_review_inputs.py:6`、`tests/test_six_constraints.py:4`、`tests/test_trajectory_optimizer.py:166,187`
- **pydicom**（4 个文件，7 处） `funcs/data_load_page.py:23,24`、`funcs/gen_pickle.py:3`、`planning/batch_inputs.py:12,14`、`tests/test_batch_export.py:131,132`
- **matplotlib**（5 个文件，9 处） `funcs/helpers.py:2`、`planning/demo_phantom.py:24,26`、`planning/public_trial.py:72,74`、`planning/regression.py:131,133`、`planning/screw_review.py:82,83`
- **vtk**（13 个文件，20 处） `funcs/biomechanics/fea_mesh/screw_simplified.py:38`、`funcs/biomechanics/fea_mesh/stl_repair.py:39`、`funcs/biomechanics/hu_mechanical_score.py:14`、`funcs/dicomWidget.py:5`、`funcs/optimization_panel.py:8`、`funcs/sitk2vtk.py:10,11`、`planning/_sitk2vtk.py:10,11`、`planning/anatomy/voxelize.py:18,19,80`、`planning/pose_recovery.py:24,25`、`planning/trajectory_mesh.py:68`、`tests/test_localization_review.py:18`、`tests/test_trajectory_optimizer.py:188,189`、`tests/verify_optimization_gui.py:90,91`
- **vtkmodules**（6 个文件，6 处） `funcs/ai/scorer.py:17`、`funcs/biomechanics/fea_mesh/screw_simplified.py:40`、`funcs/biomechanics/fea_mesh/stl_repair.py:42`、`funcs/dicomWidget.py:4`、`funcs/imageView_page.py:18`、`funcs/thresholdSegmentationEditor.py:11`
- **pyvista**（19 个文件，19 处） `funcs/ai/geometry.py:10`、`funcs/ai/inference.py:11`、`funcs/ai/predictor.py:10`、`funcs/biomechanics/fea_mesh/stl_repair.py:160`、`funcs/data_load_page.py:27`、`funcs/gen_pickle.py:4`、`funcs/helpers.py:4`、`funcs/imageView_page.py:11`、`funcs/leftBarWidget.py:1`、`funcs/result_page.py:7`、`funcs/screwController.py:1`、`funcs/thresholdSegmentationEditor.py:12`、`planning/anatomy/voxelize.py:91`、`planning/trajectory_mesh.py:23`、`screwDesigner/screwDesignerDialog.py:1`、`screwDesigner/screwSource.py:1`、`tests/optimizer_phantom.py:16`、`tests/test_optimization_validation.py:18`、`tests/test_trajectory.py:18`
- **PyQt5**（18 个文件，59 处） `funcs/data_load_page.py:1,11,16,18`、`funcs/dicomWidget.py:1,2,3`、`funcs/helpers.py:5`、`funcs/imageView_page.py:1,6,10,24`、`funcs/imageViewWidget.py:1,4`、`funcs/left_menu.py:5,6`、`funcs/leftBarWidget.py:7,13,14`、`funcs/mainWindow.py:1,2,5,258,263`、`funcs/modelDBWidget2.py:1,2,3,4,5,6,7,8,9`、`funcs/optimization_panel.py:9,10`、`funcs/qt_objects.py:13,14`、`funcs/result_page.py:1,5,6`、`funcs/screw_review_panel.py:7,8,9,115`、`funcs/thresholdSegmentationEditor.py:1,8`、`funcs/titleBarWidget.py:1,2,3,4`、`main.py:32,33,34`、`screwDesigner/screwDesignerDialog.py:3,4`、`tests/verify_optimization_gui.py:8,9,92,93`
- **pyvistaqt**（4 个文件，4 处） `funcs/imageView_page.py:12`、`funcs/result_page.py:9`、`funcs/thresholdSegmentationEditor.py:13`、`screwDesigner/screwDesignerDialog.py:2`
- **qdarktheme**（1 个文件，1 处） `main.py:35`
- **qtawesome**（6 个文件，6 处） `funcs/data_load_page.py:26`、`funcs/imageView_page.py:20`、`funcs/leftBarWidget.py:20`、`funcs/mainWindow.py:6`、`funcs/result_page.py:11`、`screwDesigner/screwDesignerDialog.py:10`
- **numba**（2 个文件，2 处） `funcs/imageView_page.py:36`、`tools/check_env.py:171`
- **gmsh**（1 个文件，1 处） `funcs/biomechanics/fea_mesh/stl_to_abaqus_mesh.py:132`
- **PySimpleGUI**（2 个文件，2 处） `funcs/gen_pickle.py:6`、`funcs/load_pickle.py:2`
- **cadquery**（1 个文件，1 处） `screwDesigner/screwDesignerDialog.py:215`
- **cq_warehouse**（1 个文件，1 处） `screwDesigner/screwDesignerDialog.py:217`

</details>
