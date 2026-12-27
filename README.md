# SpinePlan · 椎弓根螺钉规划研究工作台

SpinePlan 用 CT 和同一物理空间的骨掩膜研究螺钉轨迹、螺钉间的构造配合与连接棒形状。无需真实数据即可用 L3–L5 合成体模完成一次规划、复核和报告导出。

**仅供科研与教学演示，不用于临床诊疗、手术决策或导航。**

## 快速开始

在 Windows 仓库根目录运行以下 PowerShell 命令。推荐使用独立的 Python 3.11 虚拟环境。首次安装需要可用的 Python 3.11 和软件包下载源。

```powershell
py -3.11 -m venv .venv-py311
.\.venv-py311\Scripts\python.exe -m pip install -e ".[ui,viewer3d,dev]"
.\.venv-py311\Scripts\python.exe -m pip check
.\start_v2.bat --demo
```

直接入口为 `.\.venv-py311\Scripts\python.exe -B script\ui\main_v2.py --demo`。省略 `--demo` 可打开空白工作台。演示使用仓库内的 `script/tests/phantoms.py`，请保留源码目录。仅做无界面评测时可安装 `".[dev]"`。

1. 等待规划结束，在右侧查看 6 枚螺钉的 GR 分级、状态与间隙。拖动分隔条可调整四视图和表格宽度。
2. 点击一行螺钉，查看定位轴位、沿钉纵切面和横切面。点击「正交切面」返回三视图。
3. 在 3D 窗口中左键拖动旋转，滚轮缩放。「重置视角」恢复默认方向。重新规划、撤销和重做会保留视角，状态栏显示已提交的权重、平滑系数和总代价。
4. 选择「导出报告」写出静态 HTML 和 JSON。桌面端直接打开本地 CT 和可选掩膜时提供浏览功能，单节段匿名评测使用下方命令。

旧版 GUI 继续使用已有的 Python 3.9 环境、`runtime/`、`py39.bat` 和 `start.bat`。旧运行包需另备。不要将旧环境中的二进制库复制到新虚拟环境。V2 的依赖与 Python 版本范围见 `pyproject.toml`。

## 四层架构

| 层次 | 位置 | 主要职责 |
| --- | --- | --- |
| UI 壳层 | `script/ui/` | PyQt5 工作台、MPR 交互、PyVistaQt 桌面 3D |
| 无 UI 应用层 | `script/app/` | 病例会话、任务取消、窗宽窗位、切片、规划编排、历史与导出 |
| 核心引擎 | `script/planning/`、`script/implant_lib/` | 物理坐标、解剖定位、安全评估、候选生成、构造优化和植入物几何 |
| 基础运行层 | Python、NumPy、SimpleITK、VTK 等 | 数值运算、医学影像与按需加载的网格处理 |

UI 调用应用服务，命令行评测直接调用同一组服务与核心接口。物理坐标使用 CT LPS 毫米，正方向依次为左、后、上。数组索引顺序为 z、y、x。

## 核心功能

- **M1 单钉**　椎弓根定位、有符号距离场、GR 分级、三色反馈、入点斜角、力学代理模型与参数化螺钉。
- **M2 多钉**　按节段和侧别构建候选池，通过穷举或确定性坐标下降优化构造，拟合连接棒并评估弯角和钉尾偏距。可比较冠状 Cobb、SVA、PT、PI、SS、LL、PI−LL 七项参数，导出 HTML 与 JSON。
- **M3 桌面工作台**　联动三视图与 3D 场景，支持单钉复核、方案历史、权重预设及 Pre/Post 表。
- **M4 匿名评测**　逐侧记录定位状态、候选数和失败原因，仅对存在合格候选的侧别评估构造。

## 单节段匿名评测

使用已脱敏的三维标量 CT 和单椎体骨掩膜，支持 MHA、MHD、NIfTI。两者的尺寸、间距、原点、方向必须匹配。掩膜非零正值代表骨。请将下列示例输入替换为本地配对文件，每次使用独立输出目录和匿名代号。

```powershell
.\.venv-py311\Scripts\python.exe -B script\tools\eval_real_case.py --ct "result\input\ct.mha" --mask "result\input\bone.mha" --level L4 --case-id ANON_CASE --out-dir "result\eval_l4" --weights balanced --smooth-lambda 0
```

- `--level` 默认 L4，`--case-id` 默认 ANON_CASE。代号仅用字母、数字、短横线和下划线。不要使用个人标识或原始文件名。
- `--weights` 可选 `balanced`、`safety_first`、`biomechanics_first`、`rod_alignment_first`。`--smooth-lambda` 为非负平滑系数。单节段同侧仅一枚螺钉时不生成连接棒。
- 首先查看 `summary.json` 的 `sides`、`planned_sides` 和 `reports`。双侧可行时状态为 `feasible`，仅一侧可用且该侧可行时为 `partial`。无候选为 `no_candidates`，构造不可行为 `infeasible`。后两种情况只写本次评测摘要。定位未收敛时不会采用最后一轮轴线。
- 可行构造额外生成 `construct_report.json` 和 `construct_report.html`。报告中的可行性仅适用于实际参与优化的侧别。请勿将影像、掩膜或病例报告提交至版本库。

## 回归验收

```powershell
.\.venv-py311\Scripts\python.exe -B script\tools\smoke_m2_headless.py
.\.venv-py311\Scripts\python.exe -B script\ui\main_v2.py --offscreen-smoke result\m4_ui_smoke
.\.venv-py311\Scripts\python.exe -m pytest script/tests
```

无界面冒烟使用合成数据。离屏 UI 冒烟输出窗口截图及报告，3D 区采用有明确标识的二维投影。真实 OpenGL 交互须在有图形驱动的桌面上复检。

## 验证边界

- 演示病例由单椎体体模平移组合，Pre/Post 变化为合成示例。真实掩膜可能出现椎管缺失、边界截断或轴线不收敛。
- 匿名评测的候选长度为 30、35、40 mm，外径为 3、5.5、6.5 mm，均为研究搜索参数。F5 为 CT 螺纹壳采样值。拔出力使用固定密度泡沫代理模型，不能由该数值推断个体实际拔出力。
- `Feasible` 只表示所评估构造满足软件定义的约束。测试通过不能证明临床安全性或疗效。
