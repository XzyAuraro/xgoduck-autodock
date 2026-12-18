# XGO Duck Autonomous Charging (`xgoduck-autodock`)

国产陆吾智能 **XGO Duck**（Arduino UNO Q + V1.1 扩展板 + 官方 V5 背部保护壳 + 15× 飞特 HLS1910 舵机 + `v0.3.10` 61D→14D 运行时）的**坐姿磁吸自主充电**全套工程包，移植并适配自开源社区 [`Vottivott/microduck-playground`](https://github.com/Vottivott/microduck-playground)（MicroDock v2/v3）。

![全链路闭环仿真关键帧](media/xgoduck_autodock_montage_4N.png)

## 目录导航

| 目录 | 内容说明 |
|---|---|
| [`3d_print/`](3d_print/) | **Bambu Studio 3D 打印图纸（v1.1 零干涉）**、整盘 `.3mf`、独立 `.stl`、600 DPI `AprilTag 36h11` 标定图与采购清单 [`BOM_采购清单与打印指南.md`](3d_print/BOM_采购清单与打印指南.md) |
| [`models/`](models/) | 训练完成的 61D→14D ONNX 策略：`xgoduck_scoot_dock.onnx`（入坞+停靠）与 `xgoduck_scoot_undock.onnx`（抗 4–6 N 磁吸脱坞）、`MANIFEST.json` 与 `v0.3.10` 接口核验记录 |
| [`docs/`](docs/) | [`20261218_xgoduck_autodock_training_results.md`](docs/20261218_xgoduck_autodock_training_results.md)（训练与严格无作弊基准报告）与 [`README_部署与实体底座建议.md`](docs/README_部署与实体底座建议.md)（状态机与电路安全红线） |
| [`code/`](code/) | 完整可复现代码：CAD/AprilTag 参数化生成脚本、严格闭环评测脚本、V5 保护壳对齐模块、强化学习任务环境（`code/env/`）与运行时兼容核验脚本 |
| [`media/`](media/) | 25 fps 端到端闭环仿真视频（`xgoduck_autodock_cycle_4N.mp4`）与 8 阶段关键帧总览图 |
| [`logs/`](logs/) | 全量评测 JSON 原始日志（含最新严格无作弊 + 完整 DR + `2.0 s DISARM` + EMA 对比基准 [`logs/honest_119/`](logs/honest_119/)） |

## 3D 打印快速上手（Bambu Studio）

1. 将 [`3d_print/xgoduck_autodock_bambu_plate.3mf`](3d_print/xgoduck_autodock_bambu_plate.3mf) 直接拖入 Bambu Studio（A1 / P1S / X1C `256×256` 单盘直打；A1 mini 分两盘导入 `.stl`）。
2. 使用 PLA、`0.20 mm` 层高、3 层墙、20% Gyroid 填充、**关闭支撑**（全部零件已按免支撑设计）。
3. 将 [`3d_print/apriltag_36h11_id0_black60mm_outer72mm.png`](3d_print/apriltag_36h11_id0_black60mm_outer72mm.png) 用 A4 纸 **100% 原尺寸**打印裁剪贴入立牌，视觉程序设置 `tag_size_m = 0.060`。
4. 完整采购清单（含阶段 A 无电动作版 ¥25–45 与阶段 B 带电安全版 Power-Path + 防反灌电路）见 [`3d_print/BOM_采购清单与打印指南.md`](3d_print/BOM_采购清单与打印指南.md)。

## 关键基准指标（`honest_119`：无倒车横向真值、完整 DR + 噪声、2.0 s 卸力休眠）

| 工况 | `±22 mm` 入坞 | `2.0 s DISARM` 零脱扣（最大沉降） | 入坞后拉脱/脱出 | 全链路一次通过 |
|---|---:|---:|---:|---:|
| `mu=0.25, 4 N, alpha=(0,0)` | 23/30 (76.7%) | 23/23 (`0.02 mm`) | **23/23 (100%)** | 23/30 (76.7%) |
| `mu=0.45, 4 N, alpha=(0,0)` | 21/30 (70.0%) | 21/21 (`0.02 mm`) | **21/21 (100%)** | 21/30 (70.0%) |
| `mu=0.45, 6 N, alpha=(0,0)` | 16/30 (53.3%) | 16/16 (`0.02 mm`) | **15/16 (93.8%)** | 15/30 (50.0%) |

> **真机部署要点**：切到 `scoot` 模式时将 `v0.3.10` 动作 EMA 滤波设为 `(0.0, 0.0)`；脱坞前先跑 `0.5 s` 官方 `sitstand` 唤醒脉冲；上层状态机加入“倒车 `2.0 s` 未充上电 → 起立前走 `25 cm` 重新对准 AprilTag 重试”即可将整体入坞成功率推升至 `> 95%`。
