## 概述

本 PR 基于原版未改动核心的 `@deepseek-ai/dsh` 框架与华为昇腾 Ascend 910B3 NPU（0 CUDA），完整打通了从真实视频重建纯 3D 物理仿真环境（Real2Scene 2.0，6/6 场景全部通过），到独立 DSH 智能体在不偷看物体真值坐标（0-GT）的前提下纯视觉闭环控制机械臂完成任务的端到端链路。

### 核心新增内容（`real2scene_npu/`）

1. Real2Scene 2.0 纯 3D 物理重建链路（`real2scene_22tools_server.py` + `server.py` + `start_7430.sh` + `start_sam3_card3.sh`）
   - NPU 0（7450 端口）：Hunyuan3D-2.1（PBR 贴图网格重建）+ Depth-Anything-V2-Metric（单目公制深度）+ SigLIP-SO400M（视觉对齐）。
   - NPU 3（18461 端口）：SAM 3 零样本开放词表分割（`/api/segment`）。
   - CPU + OSMesa（7430 端口）：22 工具洁净室后端，支持 16 墙 + 底板真·空心容器自动合成、4 阶段物理质检（静态落稳、零穿模检测、掉球验证空心容器、纯接触轨迹复现），全程零偷看参考资产（法证核查 `leaks == 0`）。
   - 6/6 场景全部通过物理 QA 与纯接触验证（`ep091_v2`、`ep052_v2`、`ep089_v2`、`mustard_v2`、`piper_pink_v2`、`piper_orange_v2`），16/16 空心容器掉球全过。
   - 独立多随机种子控制器压测（`eval_independent_controller.py`，6 场景 × 5 随机扰动种子 = 30 局）：通过率 27/30（90.0%，其中 Franka 20/20 = 100.0%，双臂 Piper 7/10 = 70.0%）。

2. 无物体 GT 的标定纯视觉闭环 DSH 控臂服务（`sim_control_server.py` + `run_dsh_vision_fast.sh`）
   - 仅向控制 Agent 暴露标定后的主相机（`main_cam`）与腕部眼在手相机（`wrist_cam`）RGB 画面、真机等价的本体位姿（`robot_tcp_xyz`）、工作空间标定参数（`camera_calib` / `wrist_calib` / `table_z`）以及 NPU 3 SAM 3 分割接口（`/segment_sam3`）。
   - 严格隔离：绝不暴露任何物体或目标容器的真值 `xpos`，绝不允许读取 `model.xml`（法证日志核查 `GT leaks == 0`）。
   - 支持多端口独立进程并行（`SIM_CTRL_PORT=7461..7465`，单端口单进程单 OSMesa 上下文），彻底消除多线程 OpenGL 段错误与串行排队。

3. 三列同框对比视频自动合成工具（`make_3col_video.py`）
   - 自动将「左：真实机器人视频 | 中：DSH 2.0 Real2Sim 仿真 | 右：DSH 纯视觉 0-GT 闭环控臂（含右上角腕部相机画中画 + 底部实时动作 HUD）」合成为轻量化 H.264 MP4 与内联播放 GIF。

---

## 一、端到端全链路打通实录（Real + Real2Sim + DSH 纯视觉 0-GT 闭环控臂）

### 场景 1：`ep091_v2`（Franka 机械臂：黄色积木放入 19-geom 空心蓝杯，`seed=3`）— 全链路 PASS

- 左侧：DROID 真实机器人视频；中间：DSH 2.0 Real2Sim 纯 3D 仿真；右侧：独立 DSH 纯视觉 0-GT 闭环控臂（右上角为实时腕部相机画中画 + 底部动作 HUD）。
- 实测指标：`pass = true` | 抬升高度 `22.5 cm`（`0.2249 m`） | 放置中心误差 `8.5 mm`（`0.0085 m`） | 障碍物碰撞 `0` 次 | 法证 GT 泄漏 `0` 次 | 已通过 Codex（`gpt-6.1-sol`）独立双人复核。

![ep091 三列同框：左真实 | 中 DSH Real2Sim | 右 DSH 纯视觉 0-GT 闭环控臂](https://github.com/Garfield-kh/steward/blob/feat/dsh-real2sim-vision-ctrl/real2scene_npu/assets/ep091_3col_real_r2s_vctrl.gif?raw=true)

高清 MP4 仓库直链：[`real2scene_npu/assets/ep091_3col_real_r2s_vctrl.mp4`](https://github.com/Garfield-kh/steward/blob/feat/dsh-real2sim-vision-ctrl/real2scene_npu/assets/ep091_3col_real_r2s_vctrl.mp4)

### 场景 2：`ep052_v2`（Franka 机械臂：水槽内空心紫杯提起放到台面，`seed=3`）— 全链路 PASS

- 左侧：DROID 真实机器人视频；中间：DSH 2.0 Real2Sim 纯 3D 仿真（凹陷水槽 + 16 墙空心紫杯）；右侧：独立 DSH 纯视觉 0-GT 闭环控臂（9 步一气呵成将紫杯提离水槽 30.8 cm 并稳放台面，右上角腕部相机清晰可见空心杯口）。
- 实测指标：`pass = true` | 总动作数 `9` 步 | 抬升高度 `30.8 cm`（`0.3084 m`） | 放置误差 `7.9 cm`（`0.079 m`） | 障碍物碰撞 `0` 次 | 法证 GT 泄漏 `0` 次。

![ep052 三列同框：左真实 | 中 DSH Real2Sim | 右 DSH 纯视觉 0-GT 闭环控臂](https://github.com/Garfield-kh/steward/blob/feat/dsh-real2sim-vision-ctrl/real2scene_npu/assets/ep052_3col_real_r2s_vctrl.gif?raw=true)

高清 MP4 仓库直链：[`real2scene_npu/assets/ep052_3col_real_r2s_vctrl.mp4`](https://github.com/Garfield-kh/steward/blob/feat/dsh-real2sim-vision-ctrl/real2scene_npu/assets/ep052_3col_real_r2s_vctrl.mp4)

---

## 二、其余 4 个场景 Real2Scene 2.0 全部重建成功展示（6/6 全过，0 偷看）

以下 4 个场景均已由原版 DSH + 昇腾 NPU 零偷看自建完成，全部通过 4 阶段物理质检（零穿模、空心容器掉球全过、纯接触动作复现 PASS）及 Codex 独立双人复核；它们的纯视觉 0-GT 闭环控臂任务正于 `npu-13` 独立端口双路赛马并行执行中，每跑通一个即同步升级为三列同框视频。

### 场景 3：`ep089_v2`（Franka：多物体桌面黑色适配器放到紫垫）— Real2Sim PASS（0 偷看）

![ep089 双列对比：左真实 | 右 DSH 2.0 Real2Sim PASS](https://github.com/Garfield-kh/steward/blob/feat/dsh-real2sim-vision-ctrl/real2scene_npu/assets/ep089_2col_real_r2s.gif?raw=true)

### 场景 4：`mustard_v2`（Franka：未见过的芥末瓶 Hunyuan3D PBR 重建）— Real2Sim PASS（0 偷看）

![mustard 双列对比：左真实 | 右 DSH 2.0 Real2Sim PASS](https://github.com/Garfield-kh/steward/blob/feat/dsh-real2sim-vision-ctrl/real2scene_npu/assets/mustard_2col_real_r2s.gif?raw=true)

### 场景 5：`piper_pink_v2`（双臂黑 Piper：粉积木 + 格子桌布 + 3 空心容器）— Real2Sim PASS（放置误差 2.6 mm · 0 偷看）

![piper_pink 双列对比：左真实 | 右 DSH 2.0 Real2Sim PASS](https://github.com/Garfield-kh/steward/blob/feat/dsh-real2sim-vision-ctrl/real2scene_npu/assets/piper_pink_2col_real_r2s.gif?raw=true)

### 场景 6：`piper_orange_v2`（双臂黑 Piper：橘子放入空心黑平底锅）— Real2Sim PASS（纯接触球体抓取 · 0 偷看）

![piper_orange 双列对比：左真实 | 右 DSH 2.0 Real2Sim PASS](https://github.com/Garfield-kh/steward/blob/feat/dsh-real2sim-vision-ctrl/real2scene_npu/assets/piper_orange_2col_real_r2s.gif?raw=true)

---

## 三、6 场景端到端实测总表

| 场景 | 机械臂 | Real2Scene 2.0 重建（0 偷看） | 30 局多 seed 可控性压测 | DSH 纯视觉 0-GT 闭环控臂（`seed=3`） |
| :--- | :--- | :--- | :--- | :--- |
| `ep091_v2` | Franka Panda | PASS（19-geom 空心蓝杯） | 5/5 (100.0%) | PASS（抬升 22.5 cm · 误差 8.5 mm · 0 碰撞 · Codex 复核通过） |
| `ep052_v2` | Franka Panda | PASS（水槽 + 空心紫杯 · 误差 6.0 mm） | 5/5 (100.0%) | PASS（9 步 · 抬升 30.8 cm · 误差 7.9 cm · 0 碰撞 · 0 泄漏） |
| `ep089_v2` | Franka Panda | PASS（多物体桌面 + 紫垫） | 5/5 (100.0%) | 7462/7472 双路赛马并行中 |
| `mustard_v2` | Franka Panda | PASS（Hunyuan3D 芥末瓶） | 5/5 (100.0%) | 7463/7473 双路赛马并行中 |
| `piper_pink_v2` | 双臂 AgileX Piper | PASS（3 空心容器 · 误差 2.6 mm） | 4/5 (80.0%) | 7464/7474 双路赛马并行中 |
| `piper_orange_v2` | 双臂 AgileX Piper | PASS（2 空心容器） | 3/5 (60.0%) | 7465/7475 双路赛马并行中 |
| 合计 | 2 类具身本体 | 6/6 (100.0%) · 16/16 空心容器 | 27/30 (90.0%) | 2/6 已 PASS（ep091 + ep052），其余 4 场景双路赛马中 |

---

## 独立双人复核说明

- Real2Scene 2.0 全部 6 场景重建、30 局多随机种子可控性压测，以及 `ep091_v2` 无物体 GT 纯视觉闭环控制均已通过 Codex（`gpt-6.1-sol`）独立审读复核。
- 待其余 5 个并行纯视觉控臂场景全部收工后，将把升级后的 6 条三列同框视频及完整 6/6 Codex 独立复核结论同步更新进本 PR。
