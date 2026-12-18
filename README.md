# XGO Duck 自主磁吸充电（`xgoduck-autodock`）

面向国产陆吾智能 **XGO Duck**（Arduino UNO Q + V1.1 扩展板 + 官方 V5 背部保护壳 + 15× 飞特 HLS1910 舵机 + `v0.3.10` 61D→14D 运行时）的**坐姿磁吸自主充电**全套工程包，移植并适配自开源社区 [`Vottivott/microduck-playground`](https://github.com/Vottivott/microduck-playground)（MicroDock v2 / v3）。

---

## 完整端到端仿真动作演示（接近 → 转身 → 坐下 → 入坞充电 → 破磁脱坞 → 起立走离）

> 说明：以下演示动画与原视频录制于 **v1 等效底座阶段**（含精确 V5 后保护壳，完整展示 8 阶段动作流程）；最新的 **v1.2.1 刚体底座实体结构与 192 轮未见种子刚体评测结果**见下方 CAD 预览与基准表。

![国产 XGO Duck 自动入坞充电与起身离开完整闭环仿真（v1 动作流程，1.5× 速）](media/xgoduck_autodock_cycle_4N.gif)

- **完整高清 25 fps 原视频（27.7 s，v1 动作流程演示）**：[`media/xgoduck_autodock_cycle_4N.mp4`](media/xgoduck_autodock_cycle_4N.mp4)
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

## 3D 打印底座与无损接线设计（v1.2.1 零干涉齐平叠层终版）

![XGO-Dock v1.2.1 CAD 预览与 Bambu 整盘排布](3d_print/xgoduck_dock_cad_preview.png)

1. **v1.2.1 关键机械与齐平防坑设计（双项程序校核通过）**：
   - **矮导轨防卡滞**：后部喇叭口导轨高度仅 **`20 mm`**（直段 `X=0..24 mm` 内宽 `±33 mm` 包住原厂 V5 下沿 `±29.9 mm`，`X=24..48 mm` 敞口至 `±56 mm`），与入坞后仰 15° 的 2 号背贴支架下沿（`30.8 mm`）保持 **`+10.8 mm`** 垂向净空，彻底杜绝导轨卡死；
   - **齐平宽铜片 + 短弹簧针（零缩进气隙、防反接）**：底座 `15°` 斜面设置 3 条 **`41×8×1.5 mm` 齐平槽**（上 `+` / 下 `-` 配标准 **`1.5 mm` 单面 FR4 覆铜板条**，居中配 **`1.5 mm` 镀锌钢条**，中心高 `52.0 mm` 距床面）；2 号支架设 **`3.0 mm` 齐平磁铁槽**（配 `3.0 mm` 扁磁铁，零空气隙）与上下两颗 `5.5 mm` 短针槽（限定**总长 `7.0–8.0 mm`、伸出 `2.0–2.5 mm`** 的短款单针 Pogo-Pin）；横向容差 **`±12 mm`**、垂向容差 **`±3.5 mm`**，物理上彻底杜绝左右偏歪反接；
   - **Bambu Studio 切片**：A1 / P1S / X1C / X2D 直接拖入 [`3d_print/xgoduck_autodock_bambu_plate.3mf`](3d_print/xgoduck_autodock_bambu_plate.3mf)（PLA、`0.20 mm` 标准层高、3 层墙、20% Gyroid、免支撑，约 `139 g`）；A1 mini 分两盘导入 `.stl`。
2. **AprilTag 打印**：将 [`3d_print/apriltag_36h11_id0_black60mm_outer72mm.png`](3d_print/apriltag_36h11_id0_black60mm_outer72mm.png) 用 A4 纸 **100% 原尺寸**打印裁剪贴入立牌（黑边 `60.1 mm` / 外框 `72.1 mm`，视觉解算填 `tag_size_m = 0.060`）。
3. **无损电路接线与采购清单**：详见 [`3d_print/BOM_采购清单与打印指南.md`](3d_print/BOM_采购清单与打印指南.md)（阶段 A 通断检测必须加 **`10 kΩ + 3.3 V` 稳压管钳位或 `PC817` 光耦** 防 12 V 误接烧板；阶段 B 装电前须实测起身峰值电流并核实所购真 Power-Path 模块放电能力与原装电池 2S BMS）。

![v1.2.1 齐平叠层结构与安全无损电气接线示意图](docs/xgoduck_autodock_wiring_schematic.png)

---

## 1:1 刚体底座严格基准评测（`rigid64_unseen_124`，192 轮全新未见种子）

测试条件：**完全移除虚拟顶罩与虚拟回正扭矩**、在 MuJoCo 中构建 1:1 v1.2 静态刚体底座（含 `2.0 mm` 导滑底板台阶、`15°` 斜塔、`20 mm` 矮导轨）及 `12 g` 2 号背贴支架刚体碰撞体、固定底座物理高度 `52.0 mm`、无倒车 `y_est` 真值、开启完整 DR + 传感器噪声、磁力随横向/垂向错位衰减、含 `2.0 s` 舵机完全卸力（`DISARM`），按**真实宽铜片电气导通判据**（`gap ≤ 3.5 mm, |dy| ≤ 12.0 mm, |dz| ≤ 3.5 mm`）在全新未见种子（`201 / 202 / 203`）上每组实测 **64 轮**：

| 测试工况（每组 64 轮全新未见种子） | 电气导通入坞（1→2→3试） | 最终 `\|dy\|` P50 / 最大 | 最终 `\|dz\|` P50 / 最大 | `2.0 s DISARM` 零脱扣（最大沉降） | 破磁脱出 / 起立走离 | **全链路通过（95% Wilson CI）** |
|---|---:|---:|---:|---:|---:|---:|
| **`mu=0.45, 4 N`（PLA 打印底座，推荐）** | `47 → 60 →` **63/64 (98.4%)** | `3.7 / 4.7 mm` | `0.6 / 1.5 mm` | **63/63** (`0.05 mm`) | **63/63** / **63/63** | **63/64 (98.4%)** `[91.7%, 99.7%]` |
| **`mu=0.25, 4 N`（极滑瓷砖）** | `42 → 53 →` **56/64 (87.5%)** | `4.5 / 7.3 mm` | `1.0 / 1.9 mm` | **56/56** (`0.39 mm`) | **56/56** / **56/56** | **56/64 (87.5%)** `[77.2%, 93.5%]` |
| **`mu=0.45, 6 N`（PLA 强磁吸边界）** | `39 → 52 →` **60/64 (93.8%)** | `3.5 / 4.9 mm` | `0.4 / 1.3 mm` | **60/60** (`0.08 mm`) | 55/60 / **60/60** | **55/64 (85.9%)** `[75.4%, 92.4%]` |
| **三组合计（192 轮未见样本）** | **179/192 (93.2%)** | `≤ 7.3 mm` | `≤ 1.9 mm` | **179/179 (100%)** | 174/179 / **179/179** | **174/192 (90.6%)** |

> **关键结论、部署要点与上真机必核对项**：
> 1. **装好双弹簧针与磁铁后，务必用弹簧秤把“净拉脱力”标定在 `3–4 N`**：在无顶罩刚体仿真中，所有 `4 N` 样本均在 `0.5 s sitstand` 唤醒回正期间即顺利剥离磁铁（`release_s = 0.0`），随后 100% 脱出、起立并走离；而 `6 N` 组有 4/60 例在唤醒后未剥离、随后 `scoot_undock` 也未拉开——因此实机**切勿把净拉力调得超过 `5 N`**（且注意扣除双弹簧针约 `0.6–1.5 N` 的外顶反推力）；
> 2. **无虚拟顶罩下脱坞最大偏航增至 `29.5°–38.4°`**，全部 `4 N` 入坞样本仍 **100%** 脱出 ≥70 mm、平稳起立并走离；
> 3. **部署须知**：切到 `scoot_dock` / `scoot_undock` 时将 `v0.3.10` 动作 EMA 设为 `(0.0, 0.0)`；脱坞前先跑 `0.5 s` 官方 `sitstand` 唤醒脉冲；
> 4. **上真机装配前必核对项（仿真未覆盖环节）**：① 粘底座覆铜板前先实测真机坐姿下 2 号支架实际离地高度（仿真标定为 `52.0 mm` 距地面 / `50.0 mm` 距导滑面，余量 `±3.5 mm`）；② 实物核实 `X=48 mm` 矮导轨敞口与坐姿双腿无干涉；③ 仿真中 AprilTag 建模为加性位姿噪声（未含视场遮挡/延迟），且 `runtime_parity_v0310.json` 耗时为 Windows x86 CPU 测得，尚未在 UNO Q ARM 上实测；④ 阶段 B 装电前须实测起身峰值电流、核实具体充电板真 Power-Path 放电能力及原装电池 2S BMS 保护板。

---

## 致谢

本项目坐姿入坞/脱坞训练思路与状态机框架参考自开源社区 [`Vottivott/microduck-playground`](https://github.com/Vottivott/microduck-playground)（Apache-2.0），基础模型与运行时基于国产陆吾智能官方 [`LuwuDynamics/xgoduck_rl`](https://github.com/LuwuDynamics/xgoduck_rl) 与 `v0.3.10` 固件。
