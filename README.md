# XGO Duck 自主磁吸充电（`xgoduck-autodock`）

面向国产陆吾智能 **XGO Duck**（Arduino UNO Q + V1.1 扩展板 + 官方 V5 背部保护壳 + 15× 飞特 HLS1910 舵机 + `v0.3.10` 61D→14D 运行时）的**坐姿磁吸自主充电**全套工程包，移植并适配自开源社区 [`Vottivott/microduck-playground`](https://github.com/Vottivott/microduck-playground)（MicroDock v2 / v3）。

---

## 完整端到端仿真演示（接近 → 转身 → 坐下 → 入坞充电 → 破磁脱坞 → 起立走离）

![国产 XGO Duck 自动入坞充电与起身离开完整闭环仿真（1.5× 速）](media/xgoduck_autodock_cycle_4N.gif)

- **完整高清 25 fps 原视频（27.7 s，含 V5 后保护壳与 4 N 磁吸接触）**：[`media/xgoduck_autodock_cycle_4N.mp4`](media/xgoduck_autodock_cycle_4N.mp4)
- **8 阶段关键帧总览**：

![8 阶段关键帧总览](media/xgoduck_autodock_montage_4N.png)

---

## 仓库目录导航

| 目录 | 说明 |
|---|---|
| [`3d_print/`](3d_print/) | **Bambu Studio 3D 打印图纸（v1.2 零干涉终版）**、整盘 `.3mf`、独立 `.stl`、600 DPI `AprilTag 36h11` 标定图与采购清单 [`BOM_采购清单与打印指南.md`](3d_print/BOM_采购清单与打印指南.md) |
| [`models/`](models/) | 训练完成的 61D→14D ONNX 策略：`xgoduck_scoot_dock.onnx`（入坞+停靠）与 `xgoduck_scoot_undock.onnx`（抗 4–6 N 磁吸脱坞）、[`MANIFEST.json`](models/MANIFEST.json) 与 `v0.3.10` 接口核验记录 |
| [`docs/`](docs/) | [`20261218_xgoduck_autodock_training_results.md`](docs/20261218_xgoduck_autodock_training_results.md)（训练与 1:1 刚体底座基准报告）、[`README_部署与实体底座建议.md`](docs/README_部署与实体底座建议.md) 与 [`xgoduck_autodock_wiring_schematic.png`](docs/xgoduck_autodock_wiring_schematic.png) |
| [`code/`](code/) | 完整可复现源码：参数化 CAD/AprilTag 生成脚本（v1.2）、1:1 刚体底座闭环评测脚本、V5 外壳配准模块、强化学习任务环境（`code/env/`）与运行时兼容核验脚本 |
| [`media/`](media/) | 完整闭环仿真视频（`.mp4`）、README 动图（`.gif`）与 8 阶段关键帧拼图 |
| [`logs/`](logs/) | 全量评测 JSON 原始日志（含最新 192 轮未见种子 1:1 刚体底座基准 [`logs/rigid64_unseen_124/`](logs/rigid64_unseen_124/) 及历史对照日志） |

---

## 3D 打印底座与无损接线设计（v1.2 零干涉终版）

![XGO-Dock v1.2 CAD 预览与 Bambu 整盘排布](3d_print/xgoduck_dock_cad_preview.png)

1. **v1.2 关键机械防坑设计（均经程序双项校验通过）**：
   - **矮导轨防卡滞**：后部喇叭口导轨高度仅 **`20 mm`**（直段 `X=0..24 mm` 内宽 `±33 mm` 包住原厂 V5 下沿 `±29.9 mm`，`X=24..48 mm` 敞口至 `±56 mm`），与入坞后仰 15° 的 2 号背贴支架下沿（`30.8 mm`）保持 **`+10.8 mm`** 垂向净空，彻底杜绝导轨卡死；
   - **上下排布双弹簧针 + 横向宽铜片（防反接）**：底座 `15°` 斜面设置上 `+` / 中 `41×8 mm` 镀锌钢吸合条 / 下 `-` 三层凹槽（中心高 `52.0 mm` 距床面），横向容差 **`±12 mm`**、垂向容差 **`±3.5 mm`**，绝不会因左右偏歪造成正负极短路反接；
   - **Bambu Studio 切片**：A1 / P1S / X1C / X2D 直接拖入 [`3d_print/xgoduck_autodock_bambu_plate.3mf`](3d_print/xgoduck_autodock_bambu_plate.3mf)（PLA、`0.20 mm` 标准层高、3 层墙、20% Gyroid、免支撑，约 `138 g`）；A1 mini 分两盘导入 `.stl`。
2. **AprilTag 打印**：将 [`3d_print/apriltag_36h11_id0_black60mm_outer72mm.png`](3d_print/apriltag_36h11_id0_black60mm_outer72mm.png) 用 A4 纸 **100% 原尺寸**打印裁剪贴入立牌（黑边 `60.1 mm` / 外框 `72.1 mm`，视觉解算填 `tag_size_m = 0.060`）。
3. **无损电路接线与采购清单**：详见 [`3d_print/BOM_采购清单与打印指南.md`](3d_print/BOM_采购清单与打印指南.md)（阶段 A 无电动作 + `1 kΩ` 通断检测版约 ¥25–45；阶段 B 带电版优先选用**外置大功率 MOSFET ≥10 A 放电的 BQ24610 真 Power-Path 小板** + 理想二极管防反灌 + `PG/STAT` 3.3 V 入坞检测线）。

![v1.2 无损结构安装与阶段 B 电气接线示意图](docs/xgoduck_autodock_wiring_schematic.png)

---

## 1:1 刚体底座严格基准评测（`rigid64_unseen_124`，192 轮全新未见种子）

测试条件：**完全移除虚拟顶罩与虚拟回正扭矩**、在 MuJoCo 中构建 1:1 v1.2 静态刚体底座（含 `2.0 mm` 导滑底板台阶、`15°` 斜塔、`20 mm` 矮导轨）及 `12 g` 2 号背贴支架刚体碰撞体、固定底座物理高度 `52.0 mm`、无倒车 `y_est` 真值、开启完整 DR + 传感器噪声、磁力随横向/垂向错位衰减、含 `2.0 s` 舵机完全卸力（`DISARM`），按**真实宽铜片电气导通判据**（`gap ≤ 3.5 mm, |dy| ≤ 12.0 mm, |dz| ≤ 3.5 mm`）在全新未见种子（`201 / 202 / 203`）上每组实测 **64 轮**：

| 测试工况（每组 64 轮全新未见种子） | 电气导通入坞（1→2→3试） | 最终 `\|dy\|` P50 / 最大 | 最终 `\|dz\|` P50 / 最大 | `2.0 s DISARM` 零脱扣（最大沉降） | 破磁脱出 / 起立走离 | **全链路通过（95% Wilson CI）** |
|---|---:|---:|---:|---:|---:|---:|
| **`mu=0.45, 4 N`（PLA 打印底座，推荐）** | `47 → 60 →` **63/64 (98.4%)** | `3.7 / 4.7 mm` | `0.6 / 1.5 mm` | **63/63** (`0.05 mm`) | **63/63** / **63/63** | **63/64 (98.4%)** `[91.7%, 99.7%]` |
| **`mu=0.25, 4 N`（极滑瓷砖）** | `42 → 53 →` **56/64 (87.5%)** | `4.5 / 7.3 mm` | `1.0 / 1.9 mm` | **56/56** (`0.39 mm`) | **56/56** / **56/56** | **56/64 (87.5%)** `[77.2%, 93.5%]` |
| **`mu=0.45, 6 N`（PLA 强磁吸边界）** | `39 → 52 →` **60/64 (93.8%)** | `3.5 / 4.9 mm` | `0.4 / 1.3 mm` | **60/60** (`0.08 mm`) | 55/60 / **60/60** | **55/64 (85.9%)** `[75.4%, 92.4%]` |
| **三组合计（192 轮未见样本）** | **179/192 (93.2%)** | `≤ 7.3 mm` | `≤ 1.9 mm` | **179/179 (100%)** | 174/179 / **179/179** | **174/192 (90.6%)** |

> **关键结论、部署要点与已知局限**：
> 1. **推荐使用 PLA 底座（`mu ≈ 0.45`）配 `4–5 N` 磁吸力**：在 64 轮未见样本上，63/64 全部精准滑入 `±4.7 mm`、垂向 `≤ 1.5 mm`，卸力、脱坞与起立走离全部 100%，全链路达 **`98.4%`**；
> 2. **无虚拟顶罩下脱坞偏航增至 `29.5°–38.4°`**，但所有 `4 N` 样本仍 **100%** 平稳脱出、起立并走离，无一例跌倒或撞底座；
> 3. **部署须知**：切到 `scoot_dock` / `scoot_undock` 时将 `v0.3.10` 动作 EMA 设为 `(0.0, 0.0)`；脱坞前先跑 `0.5 s` 官方 `sitstand` 唤醒脉冲；
> 4. **尚未覆盖的真机环节（须在真机联调阶段实测）**：① 仿真中 AprilTag 建模为加性位姿噪声，未模拟真实相机视场遮挡、运动模糊与检测延迟；② `runtime_parity_v0310.json` 的 `0.07–0.09 ms/步` 为 Windows x86 CPU 测得，尚未在 UNO Q 板载 ARM 上实测；③ 阶段 B 装电前须实测鸭子起身峰值电流并确认原装电池自带 2S 保护板。

---

## 致谢

本项目坐姿入坞/脱坞训练思路与状态机框架参考自开源社区 [`Vottivott/microduck-playground`](https://github.com/Vottivott/microduck-playground)（Apache-2.0），基础模型与运行时基于国产陆吾智能官方 [`LuwuDynamics/xgoduck_rl`](https://github.com/LuwuDynamics/xgoduck_rl) 与 `v0.3.10` 固件。
