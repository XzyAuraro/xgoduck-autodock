# XGO Duck 自主磁吸充电（`xgoduck-autodock`）

面向国产陆吾智能 **XGO Duck**（Arduino UNO Q + V1.1 扩展板 + 官方 V5 背部保护壳 + 15× 飞特 HLS1910 舵机 + `v0.3.10` 61D→14D 运行时）的**坐姿磁吸自主充电**全套工程包，移植并适配自开源社区 [`Vottivott/microduck-playground`](https://github.com/Vottivott/microduck-playground)（MicroDock v2 / v3）。

---

## 完整端到端仿真演示（接近 → 转身 → 坐下 → 入坞充电 → 破磁脱坞 → 起立走离）

![国产 XGO Duck 自动入坞充电与起身离开完整闭环仿真（1.5× 速）](media/xgoduck_autodock_cycle_4N.gif)

- **完整高清 25 fps 原视频（27.7 s，含 V5 后保护壳与 4 N 磁吸接触）**：[`media/xgoduck_autodock_cycle_4N.mp4`](media/xgoduck_autodock_cycle_4N.mp4)
- **8 阶段关键帧总览**：

![8 阶段关键帧总览](media/xgoduck_autodock_montage_4N.png)

> 完整流程：① 官方 `walk` 视觉接近 → ② 原地转体 180° → ③ 官方 `sitstand` 平稳落坐 → ④ `xgoduck_scoot_dock.onnx` 坐姿倒车入坞（后靠 V5 壳形成稳定三点支撑，髋部远离硬限位）→ ⑤ 静止确认并舵机卸力（`DISARM`）充电休眠 → ⑥ `0.5 s` 官方 `sitstand` 唤醒回正 → ⑦ `xgoduck_scoot_undock.onnx` 破磁拉脱 `4–6 N` 磁铁并脱出 ≥70 mm → ⑧ 官方 `sitstand` 起立 + `walk` 走离。

---

## 仓库目录导航

| 目录 | 说明 |
|---|---|
| [`3d_print/`](3d_print/) | **Bambu Studio 3D 打印图纸（v1.1 零干涉）**、整盘 `.3mf`、独立 `.stl`、600 DPI `AprilTag 36h11` 标定图与采购清单 [`BOM_采购清单与打印指南.md`](3d_print/BOM_采购清单与打印指南.md) |
| [`models/`](models/) | 训练完成的 61D→14D ONNX 策略：`xgoduck_scoot_dock.onnx`（入坞+停靠）与 `xgoduck_scoot_undock.onnx`（抗 4–6 N 磁吸脱坞）、[`MANIFEST.json`](models/MANIFEST.json) 与 `v0.3.10` 接口核验记录 |
| [`docs/`](docs/) | [`20261218_xgoduck_autodock_training_results.md`](docs/20261218_xgoduck_autodock_training_results.md)（训练与严格无作弊基准报告）与 [`README_部署与实体底座建议.md`](docs/README_部署与实体底座建议.md)（状态机与电路安全红线） |
| [`code/`](code/) | 完整可复现源码：参数化 CAD/AprilTag 生成脚本、严格无作弊闭环评测脚本、V5 外壳配准模块、强化学习任务环境（`code/env/`）与运行时兼容核验脚本 |
| [`media/`](media/) | 完整闭环仿真视频（`.mp4`）、README 动图（`.gif`）与 8 阶段关键帧拼图 |
| [`logs/`](logs/) | 全量评测 JSON 原始日志（含严格无作弊 + 完整 DR + `2.0 s DISARM` + EMA 对比基准 [`logs/honest_119/`](logs/honest_119/)） |

---

## 3D 打印底座与采购快速上手（v1.1 零干涉）

![XGO-Dock v1.1 CAD 预览与 Bambu 整盘排布](3d_print/xgoduck_dock_cad_preview.png)

1. **Bambu Studio 一键导入**：
   - A1 / P1S / X1C（`256×256 mm`）：直接拖入 [`3d_print/xgoduck_autodock_bambu_plate.3mf`](3d_print/xgoduck_autodock_bambu_plate.3mf) 单盘打印（约 `142 g` PLA）；
   - A1 mini（`180×180 mm`）：分两盘导入 [`01_xgoduck_dock_base.stl`](3d_print/01_xgoduck_dock_base.stl) 与 [`02_xgoduck_v5_magnet_clip.stl`](3d_print/02_xgoduck_v5_magnet_clip.stl) + [`03_xgoduck_dock_apriltag_stand.stl`](3d_print/03_xgoduck_dock_apriltag_stand.stl)。
2. **切片参数**：PLA、`0.20 mm` 标准层高、3 层墙、20% Gyroid 填充、**关闭支撑**（全免支撑设计）；底座可开启顶面熨烫降摩擦。
3. **AprilTag 打印**：将 [`3d_print/apriltag_36h11_id0_black60mm_outer72mm.png`](3d_print/apriltag_36h11_id0_black60mm_outer72mm.png) 用 A4 纸 **100% 原尺寸**打印裁剪贴入立牌（黑边 `60.1 mm` / 外框 `72.1 mm`，视觉解算填 `tag_size_m = 0.060`）。
4. **采购清单与电路安全**：详见 [`3d_print/BOM_采购清单与打印指南.md`](3d_print/BOM_采购清单与打印指南.md)（阶段 A 无电动作版约 ¥25–45；阶段 B 带电充电版须用 **BQ25792 真 Power-Path 小板 + 理想二极管防反灌保护**，严禁在原厂 V1.1 机械电源开关闭合时直充）。

---

## 严格无作弊闭环评测结果（无倒车 `y_est` 真值 + 完整 DR/噪声 + `2.0 s DISARM` 卸力）

### 1. 真机状态机方案实测（`real_sm_v2_121`：转身前 `7 s` `vy` 精对准 + v1.1 实体 `±26 mm` 喇叭口 + 超时自动重试最多 3 试 + 脱坞轻扭破磁）

| 测试工况（30 轮，完整 DR + 噪声 + 2.0 s `DISARM`） | 入坞率（1试 → 2试 → 3试） | 撞线 `\|dy\|` P50/P90 | 滑入 `±10 mm` 中心槽 | `2.0 s DISARM` 零脱扣 | 破磁拉脱 / 脱出 | **全链路通过** |
|---|---:|---:|---:|---:|---:|---:|
| **`mu=0.25, 4 N, alpha=(0,0)`**（光面瓷砖） | `27 → 30 →` **30/30 (100%)** | `5.5 / 6.0 mm` | **30/30 (100%)** | **30/30** (`0.02 mm`) | **30/30 / 30/30** | **30/30 (100%)** |
| **`mu=0.45, 4 N, alpha=(0,0)`**（PLA/木面） | `25 → 28 →` **29/30 (96.7%)** | `5.8 / 6.5 mm` | **29/30 (96.7%)** | **29/29** (`0.03 mm`) | **29/29** / 28/29 | **28/30 (93.3%)** |
| **`mu=0.45, 6 N, alpha=(0,0)`**（强磁吸） | `23 → 27 →` **29/30 (96.7%)** | `6.0 / 6.6 mm` | **29/30 (96.7%)** | **29/29** (`0.02 mm`) | **29/29** / 26/29 | **26/30 (86.7%)** |

### 2. 单次裸测底线对照（`honest_119`：无 `vy` 精对准、无实体喇叭口斜壁、仅 1 次尝试）

| 测试工况 | `±22 mm` 入坞 | 撞线 `\|dy\|` P50/P90 | `2.0 s DISARM` 零脱扣（最大沉降） | 入坞后拉脱/脱出 | 全链路一次通过 |
|---|---:|---:|---:|---:|---:|
| `mu=0.25, 4 N, alpha=(0,0)`（光面瓷砖） | 23/30 (76.7%) | `16.0 / 33.4 mm` | **23/23** (`0.02 mm`) | **23/23 (100%)** | 23/30 (76.7%) |
| `mu=0.45, 4 N, alpha=(0,0)`（PLA/木面） | 21/30 (70.0%) | `17.2 / 44.3 mm` | **21/21** (`0.02 mm`) | **21/21 (100%)** | 21/30 (70.0%) |
| `mu=0.45, 6 N, alpha=(0,0)`（强磁吸） | 16/30 (53.3%) | `21.9 / 42.1 mm` | **16/16** (`0.02 mm`) | **15/16 (93.8%)** | 15/30 (50.0%) |
| `mu=0.45, 4 N, EMA=(0.35,0.45)`（官方默认滤波） | 19/30 (63.3%) | `18.8 / 54.5 mm` | **19/19** (`0.02 mm`) | 17/19 (89.5%) | 17/30 (56.7%) |

> **关键结论与真机部署要点**：
> 1. 加上完整真机状态机（`vy` 精对准 + 实体 `±26 mm` 喇叭口 + 自动重试 + 脱坞轻扭破磁）后，三组总计入坞率达 **`88/90 (97.8%)`**、破磁拉脱 **`88/88 (100%)`**、`DISARM` 卸力 **`88/88 (100%)`**、全链路通过率 **`84/90 (93.3%)`**（光面瓷砖 `4 N` 达 **`30/30 = 100%`**，PLA `4 N` 达 **`28/30 = 93.3%`**）；
> 2. 切到 `scoot_dock` / `scoot_undock` 时须将 `v0.3.10` 的动作 EMA 滤波设为 `(0.0, 0.0)`，脱坞前先跑 `0.5 s` 官方 `sitstand` 唤醒脉冲；
> 3. 完整原始日志见 [`logs/real_sm_v2_121/`](logs/real_sm_v2_121/)、[`logs/real_sm_120/`](logs/real_sm_120/) 与 [`logs/honest_119/`](logs/honest_119/)。

---

## 致谢

本项目坐姿入坞/脱坞训练思路与状态机框架参考自开源社区 [`Vottivott/microduck-playground`](https://github.com/Vottivott/microduck-playground)（Apache-2.0），基础模型与运行时基于国产陆吾智能官方 [`LuwuDynamics/xgoduck_rl`](https://github.com/LuwuDynamics/xgoduck_rl) 与 `v0.3.10` 固件。
