# 从第 3070 帧接续桌面擦拭仿真：纯二维薄壳折叠布料开环复现版（F2b）

本目录在完全不修改原版 `examples/towel_replay/solve.py` 的前提下，提供基于**公开发布版 `stiff-physics v0.8.5.5` wheel** 的纯二维薄壳（`dimensions=2` Baraff–Witkin FEM）真实折叠珊瑚绒抹布完整复现方案（选定版本 **F2b**）。

- **演示视频（3071→3944 帧，30 fps，双视角同步）**：[`towel_wipe_f2b_sim.mp4`](./towel_wipe_f2b_sim.mp4)（左：标定头部全局视角 ｜ 右：近景跟随视角 + 实时夹持力/支撑力/布面高度 HUD）
- **预计算完整轨迹缓存（免重跑直接渲染/分析）**：见本仓库 Release [`cloth-towel-f2b-20261203`](https://github.com/haoxiangNtu/photara-forge/releases/tag/cloth-towel-f2b-20261203) 中的 `f2_shift_towel_b2e6_cloth.npz`

![F2b 六阶段关键帧总览（3080 初始、3115 抓握、3160 提起、3450 擦桌、3800 送回、3940 落桌）](./f2b_keyframes.jpg)

---

## 1. 核心结果摘要

| 指标 | 原版 `examples/towel_replay/solve.py` | 本方案 **F2b** (`examples/towel_replay_cloth`) |
| :--- | :--- | :--- |
| **求解器版本** | 本地原生构建 `0.8.5.5+mpm`（未在 Linux 公开 wheel 验证） | **Linux 公开版 [`stiff-physics v0.8.5.5`](https://github.com/haoxiangNtu/stiff-physics/releases/tag/v0.8.5.5) 原生运行，零 C++ 改动** |
| **毛巾网格与本构** | `448` 外层节点切分为 2 片四面体厚板（`dimensions=3`, `880` 节点, `E=40 kPa`） | **`dimensions=2` 薄壳连续 `2×3` 六层真毛巾折叠（`10,332` 顶点，`20,252` 三角面，`52 g`）** |
| **额外连接约束** | 仅 `y_max` 单边共节点连接 | **零 `stitch` / `pin` 约束**，纯连续流形折痕 + 层间 IPC 摩擦接触 |
| **手掌轨迹与求解方式** | 硬编码铲取倾角 + 擦水闭环追踪 + 每帧最多 14 组随机扰动检查点回滚 | **100% 零改动沿用 `reference_motion.npz` 原轨迹**，单遍前向开环直通 `3071→3944` |
| **桌面餐具刚体** | `Fixed` 固定障碍物 + 脚本轨迹排斥绕行 | **`Free` 真实可推动刚体**（盘+水果 `1.0 kg`、水壶 `0.8 kg`、水杯 `0.2 kg`） |
| **抓握稳定夹缝 / 夹持力** | 力控钳位 `5.8–6.8 N` | **`15.2 mm` / `56.5 N`**（电机指令柔顺位置弹簧伺服，贴近真机实测 `14.5 mm / 42 N`） |
| **全程保层表现（`3835` 帧）** | 双板在搬运段易失去双侧接触 | **`6 / 6` 层全程零滑脱**（首层滑出帧：无；`3800` 帧送回层间分散仅 **`22.7 mm`**，质心距指尖 **`2.14 cm`**） |

---

## 2. 环境准备与一键复现

### 2.1 安装依赖（Python 3.11 + CUDA）

```bash
# 1. 下载并安装公开版 stiff-physics v0.8.5.5 wheel（Linux x86_64, Python 3.11）
gh release download v0.8.5.5 -R haoxiangNtu/stiff-physics -p "stiff_physics-0.8.5.5-cp311-cp311-linux_x86_64.whl"
python -m pip install ./stiff_physics-0.8.5.5-cp311-cp311-linux_x86_64.whl

# 2. 安装场景读取与几何依赖（含可选离线视频渲染依赖 pyrender / Pillow）
python -m pip install numpy==1.26.3 scipy==1.15.3 usd-core==26.5 trimesh==4.5.1 fast-simplification==0.1.13 pyrender Pillow
```

### 2.2 一键运行完整复现（下载交接 USD → 仿真 3071..3944 → 渲染双视角 MP4）

在仓库根目录下直接执行：

```bash
# 先跑 5 帧（3071..3075）快速验证环境（约 15 秒）：
STOP_FRAME=3075 ./examples/towel_replay_cloth/reproduce_f2b.sh

# 跑满全程 874 帧（3071..3944，单张 H20 约 88 分钟）并自动生成双视角 MP4：
./examples/towel_replay_cloth/reproduce_f2b.sh
```

等价显式命令行（可使用 `--preset f2b` 或展开全部物理参数）：

```bash
# 1. 下载第 3070 帧交接 USD（若根目录尚未下载）
gh release download video2sim-3070 -R fenghuayumo/photara-forge -p service_frames_0001_3070.usdc

# 2. 运行 F2b 全程物理仿真 -> runs/towel_f2b/cloth.npz
python -m examples.towel_replay_cloth.cloth_towel runs/towel_f2b --preset f2b --stop 3944

# 3. 离线渲染 1920x720 30fps 双视角同步视频 -> runs/towel_f2b/towel_wipe_f2b_sim.mp4
PYOPENGL_PLATFORM=egl python -m examples.towel_replay_cloth.render_sim \
    runs/towel_f2b runs/towel_f2b/towel_wipe_f2b_sim.mp4 --view dual --mp4
```

> 若只想直接验证渲染或读取轨迹数据，可从本仓库 Release 下载 `f2_shift_towel_b2e6_cloth.npz` 放入 `runs/towel_f2b/cloth.npz` 后直接执行上面第 3 步。

---

## 3. 相对于原版 `examples/towel_replay/solve.py` 的详细修改说明

### 3.1 毛巾几何拓扑与材料本构（四面体双厚板 → 二维连续 `2×3` 六层珊瑚绒薄壳）
- **原版做法**：读取交接 USD 中 `/World/TableFrame/Towel/FEM` 的 `448` 个体网格节点，切分为上下两片 `dimensions=3` 四面体软板（`E = 40 kPa`，共 `880` 节点、`2,340` 四面体），仅在远端 `y_max` 单边相连。体网格剪切锁定导致悬空时呈厚海绵块状，且两片厚板在擦拭拖拽下易发生张口滑脱。
- **本版改动（`cloth_towel.py:trifold_2x3`）**：改为公开版求解器原生支持的 `dimensions=2` Baraff–Witkin 二维薄壳（`--res 0.005`、`--thickness 0.002`、`--dhat 0.002`、总质量 `52 g`）。将单张完整 `40 × 60 cm` 长方巾严格按真机折向做 **100% 二维流形连续折叠**：
  - 先沿 `Y` 对折，闭合折脊位于近端 **`y0`**（`--y-fold near`），远端 `y1` 为双层散边；
  - 再沿 `X` 做 C 型三折成 **6 层（`L0..L5`）**，主外包闭合折脊位于右侧 **`x1`**（`--x-fold right`，顶层 `L4/L5` 绕过右侧直接包回底层 `L0/L1` 兜住中间层 `L2/L3`），左侧 `x0` 为散口边。

### 3.2 折痕鼓包与软塌的解耦（二维保角华夫格微起伏 `apply_waffle`）
- **问题根因**：`StiffGIPC` 默认启用二次弯曲能（`USE_QUADRATIC_BENDING`），其零势能自然角恒为展平态 $\theta = 0^\circ$。若单纯拉高标量弯曲模量 `--bend`（如 `4e6–6e6`）来抑制薄布软塌下垂，两侧 $180^\circ$ 折痕会变成强力预压缩弹簧，将叠布在静止时直接撑高成 `35–48 mm` 的中空圆筒。
- **本版改动（`cloth_towel.py:apply_waffle`）**：利用高斯绝妙定理（二维双向正弦微起伏具有非零高斯曲率，弯曲面板必然诱发面内拉伸），在每层平坦面板内部施加幅值 `--waffle-amp 0.00115`（`1.15 mm`）、波长 `--waffle-pitch 0.020`（`20 mm`）的珊瑚绒华夫格微织构，并通过 $C^1$ 余弦窗在所有折脊附近平滑衰减至 `0`；配合适度面内模量 `--young 2.0e6` 与 `--bend 2.0e6`，既让静止叠高保持在平整紧实的 `~18–24 mm`，又赋予悬空两翼真实的厚珊瑚绒微拱挺括度。

### 3.3 初始桌面摆放尺寸与中间偏左夹持点配准（`FOOT`）
- **问题根因**：交接 USD 原始毛巾包围盒为 `(1.033, 1.198, 0.052, 0.233)`（`16.5 × 18.1 cm`），而基于桌面四角 Sobel-RANSAC 单应性与第 `3105` 帧静态桌面 SIFT 单应性实测，真机叠放毛巾实际尺寸为 **`20.0 × 20.4 cm`**（即标准 `40 × 60 cm` 珊瑚绒巾 `2×3` 折），且真机夹爪捏在抹布**中间偏左（左翼 `43%` : 右翼 `57%`）**位置；上游 `/World/Robot` 相对桌面存在约 `-3.6 cm` 的 `X` 向配准左偏，导致原轨迹捏在旧框左边缘（仅剩约 `4.7 cm` 咬合余量），擦桌时底层极易被拽脱。
- **本版改动**：保持 `reference_motion.npz` 手掌轨迹 **100% 不动**，将 `20.0 × 20.4 cm` 抹布设于 `--foot 1.002 1.202 0.058 0.262`，使原轨迹夹爪精确捏在 **`8.3 cm : 11.9 cm`（`41.0% : 59.0%`）中间偏左**位置。左侧伸入指尖后方的咬合深度翻倍至 `8.3 cm`，彻底消除擦拭后段的底层抽脱。

### 3.4 零轨迹篡改与单遍开环求解（去除硬编码姿态、水滴追踪与回滚重试）
- **原版做法**：`solve.py` 在 `3070–3320` 帧硬编码了 `28°/68°` 铲取姿态，在 `3310–3737` 帧根据剩余溢水粒子做闭环吸引与餐具排斥修正，并在每帧接触丢失时从检查点回滚尝试最多 14 组随机位姿扰动。
- **本版改动**：完全删除姿态覆写、水滴追踪和检查点回滚重试，直接读取 `examples/towel_replay/reference_motion.npz` 的参考手掌位姿（`--palm reference`），单遍前向积分从 `3071` 一次跑通至 `3944` 帧。

### 3.5 夹爪电机弹簧伺服与手臂法向柔顺导纳
- **夹爪伺服（`--jaw servo`）**：从真机实录电机位置指令换算目标开合量 `cmd_jaw`（已打包至 `recorded_telemetry_3070_3944.npz`），通过电机刚度弹簧 `jaw_k = 38.2 kN/m` 与实测指面法向接触力平衡，夹爪自动停在抹布折叠厚度平衡位置（`gap ≈ 15.2 mm`、夹持力 `~56.5 N`），并在 `3837–3839` 帧随实录松爪指令自然张开落布。
- **手臂导纳（`--arm-k 5000 --arm-kz-grasp 50000`）**：擦拭段赋予手掌 `5000 N/m` 三轴柔顺导纳，避免手掌下探误差把抹布硬压进刚性桌面造成摩擦锁死；抓握合拢阶段（`<= 3150` 帧）将竖直向刚度提高至 `50000 N/m` 防止手指触桌反力把整个手掌往上顶起导致咬浅。

### 3.6 桌面餐具自由刚体与公开版 `v0.8.5.5` 兼容补丁（`sp_compat.py`）
- **可推开餐具（`--props free`）**：将果盘（含水果组合凸包 `1.0 kg`）、水壶（`0.8 kg`）、水杯（`0.2 kg`）从原版的 `Fixed` 刚体改为 `Free` 刚体，擦拭经过时像真机一样自然顺滑推开餐具而不卡死。
- **公开版 wheel 兼容层（`sp_compat.py`）**：
  1. 公开版 `stiff-physics 0.8.5.5` 的 `get/set_abd_body_transforms` 旋转块为转置约定，`sp_compat.apply()` 在读写两侧自动对称转置；
  2. 将缺失的 `Engine.move_kinematic_bodies` 映射至 `teleport_abd_bodies`，并在启用 `--props free` 时自动改用 `--driver set`（`set_abd_body_transforms`），规避公开版 wheel 中每步调用 `teleport_abd_bodies` 会冻结场景内其余自由刚体的副作用；
  3. 启动时清理 `<stiff_physics>/data/sorted_mesh/tmp_mesh_*` 缓存并通过 `/tmp/stiffgipc_mesh_data.lock` 互斥锁保护 `finalize()`，防止同顶点数的不同折法误读旧 METIS 缓存或多卡并发冲突；
  4. 将 `collision_detection_buff_scale` 从 `0.8` 提高至 `--buff 12`、牛顿速度容差设为 `--newton-vtol 0.05`，适配 `10,332` 节点多层紧密接触的 GPU 碰撞缓冲区。

---

## 4. 目录文件清单

| 文件 | 说明 |
| :--- | :--- |
| `cloth_towel.py` | 二维薄壳折叠毛巾物理仿真主程序（支持 `--preset f2b` 及多种折法消融参数） |
| `sp_compat.py` | 公开版 `stiff-physics v0.8.5.5` wheel 运行时兼容补丁 |
| `recorded_telemetry_3070_3944.npz` | `3070–3944` 帧实测夹爪电机指令 `cmd_jaw`、关节角及标定相机参数缓存 |
| `reproduce_f2b.sh` | 从下载 USD、运行 F2b 仿真到生成双视角 MP4 的一键复现脚本 |
| `render_sim.py` | 基于 `pyrender`（EGL）的单视角序列帧 / 双视角同步 H.264 MP4 离线渲染器 |
| `scene_assets.py` | 从 `service_frames_0001_3070.usdc` 提取桌面坐标系渲染网格缓存（`render_sim.py` 首次运行自动调用） |
| `fk.py` / `kinematic_from_usd.urdf` | G1 + Dex1 右臂 URDF 正运动学计算模块与运动学链定义 |
| `towel_wipe_f2b_sim.mp4` | 最终选定版 F2b 全程（`3071→3944` 帧，30 fps）纯仿真双视角演示视频 |
