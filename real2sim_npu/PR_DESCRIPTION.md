# Real2Sim v6：统一多机器人端到端框架（`real2sim_npu/`）

本 PR 用全新整理的 `real2sim_npu/` 替换旧版 `real2sim_npu/`（仅支持 2 种桌面臂、6 个场景）。新版统一支持 **6 种机器人、6 大真实场景类别、共 62 个场景**：

- **视频建 3D 场景**：保留昇腾 NPU 感知服务（SAM3 + Hunyuan3D + 深度估计 + 物体分类）与 22 工具视频建场器。
- **自动修画面与物理升级**：自动修相机/光照/多余家具；支持一键换装官方 G1 二指平行夹爪、把静止传送带升级成可真实转动的物理滚筒、纯视觉提亮画面（零物理改动）。
- **按机器人拆分的专属控制**：不再把所有机器人混在一起算控制，按机型拆分为 Franka 7 轴、Piper 6 轴、SO-101 5 轴、ALOHA 固定双臂、Unitree G1 人形（二指/三指 + 移动步态），并保留兼容旧版的纯视觉控制接口。
- **统一物理复验与三视角录屏**：所有通过结果均在 Ascend ARM64（`aarch64` · MuJoCo 4.1.0）上通过同一套锁死的物理校验器复验（穿透 `<= 5 mm`、放手静置 3 秒漂移 `<= 3 mm`、末尾不粘手），同步输出主视角、第三视角与水平稳像随身视角。

![按 6 种机器人类型与 6 大场景分类评测对比](docs/media/fig1_benchmark_overview.jpg)

![6 种机器人与全场景均衡实测画廊](docs/media/fig2_scene_taxonomy_gallery.jpg)

---

## 一、分构型实拍 vs 仿真视频效果直览

> 下面 10 组自动循环动图直接取自 ARM64 复验通过的真实渲染视频（左：实拍原视频｜中：仿真主视角｜右：仿真第三视角或随身腕部视角），按 **单臂（4 组）/ 双臂（4 组）/ 人形与移动操作（2 组 + 2 组折叠）** 均衡展示：

### 1. 单臂机械臂（Franka / Piper / SO-101）
- Franka 7 轴 · 桌面抓取（`ep091` 积木入蓝杯 + 随身腕部视角）：
![Franka 单臂 ep091 演示](docs/media/demo_05_tabletop_ep091_franka.gif)

- Franka 7 轴 · 厨房水槽（`ep052` 水槽取银勺放沥水架，穿透 `1.04 mm`）：
![Franka 单臂 ep052 演示](docs/media/demo_09_single_ep052_franka.gif)

- AgileX Piper 6 轴 · 盲测分拣（`U09` 双绿瓶依次放入纸箱，穿透 `1.09 mm`）：
![Piper 单臂 U09 演示](docs/media/demo_10_single_U09_piper.gif)

- SO-101 5 轴 · 盲测餐具（`U11` 抓香蕉放蓝盘，误差 `0.13 mm`）：
![SO-101 机械臂 U11 演示](docs/media/demo_08_unseen_U11_so101.gif)

### 2. 双臂机械臂（ALOHA / Piper 双臂）
- ALOHA 固定双臂 · 盲测餐具（`U08` 移白碗到粉垫，穿透 `1.91 mm`）：
![ALOHA 双臂 U08 演示](docs/media/demo_07_unseen_U08_aloha.gif)

- ALOHA 固定双臂 · 厨房桌面（`E04` 抓放花纹水杯，穿透 `1.03 mm`）：
![ALOHA 双臂 E04 演示](docs/media/demo_11_dual_E04_aloha.gif)

- AgileX Piper 6 轴双臂 · 桌面抓取（`R6_10` 桌面红块抓取，静置漂移 `0.00 mm`）：
![Piper 双臂 R6_10 演示](docs/media/demo_12_dual_R6_10_piper.gif)

- AgileX Piper 桌面双臂环境 · 分拣（`piper_pink` 紫盘取粉块 + 随身腕部视角）：
![Piper 机械臂 piper_pink 演示](docs/media/demo_06_tabletop_piper_pink.gif)

### 3. 人形与移动操作（Unitree G1）
- Unitree G1 二指夹爪 · 产线物理传送带（`L02` 106 根滚筒实转运鞋装箱，穿透 `2.64 mm`）：
![Unitree G1 产线传送带 L02 演示](docs/media/demo_02_conveyor_L02_rollers.gif)

- Unitree G1 移动人形 · 移动工厂（`FM2` 走到货架前上层取银罐放中层，穿透 `2.18 mm`）：
![Unitree G1 移动工厂 FM2 演示](docs/media/demo_03_factory_FM2_walk.gif)

<details>
<summary>展开查看更多人形场景演示（厨房二指夹爪 K02 / 移动家务跨步收鞋 HM1）</summary>

- 厨房二指夹爪 `K02`（换装官方 Dex1 二指夹爪，绕开主相机不遮挡，时长由 `82.4s` 缩至 `31.0s`，穿透 `2.87 mm`）：
![厨房 K02 演示](docs/media/demo_01_kitchen_K02_dex1.gif)

- 移动家务 `HM1`（G1 跨步到鞋架移鞋入下层 + 第三视角防穿墙，穿透 `1.79 mm`）：
![移动家务 HM1 演示](docs/media/demo_04_home_HM1_shoe.gif)

</details>

> 说明：当前 62 个基准场景里的移动任务为 6 个双足人形移动场景（`FM1–FM3` 移动工厂 + `HM1–HM3` 移动家务，6/6 全部通过）；轮式可移动底座（如 Mobile ALOHA / 轮式单双臂）目前尚未包含在这批样本中，按机型拆分的 `embodiment_ik/` 框架已预留独立接口，后续与软体仿真一并扩展。

---

## 二、62 个场景分类与实测结果

- **总计**：**52/62（83.9%，较旧版 17.7% 提升 +66.1 pp）**；其中不改任务配置直接通过 **46/62（74.2%）**，另 6 个常规场景修正有误的目标高度/绑定点后通过。
- **开发集 vs 盲测留出集**：常规开发测试集 50 个通过 **42/50（84.0%，+70.0 pp）**；代码锁死后拉取的未见盲测留出集 12 个通过 **10/12（83.3%，+50.0 pp，零修改）**。完整逐条记录见 `docs/benchmark_scoreboard_62.json`。

### 2.1 按 6 大真实应用场景分类

| 场景类别 | 场景数（含盲测） | 旧版基线 | 本版通过 | 未通过场景 |
|---|---:|---:|---:|---|
| 桌面抓取与分拣 | 24（含盲测 8） | 7/24 (29.2%) | 21/24 (87.5%, +58.3 pp) | `R6_04, E03, U07` |
| 厨房与餐具操作 | 16（含盲测 3） | 2/16 (12.5%) | 13/16 (81.2%, +68.8 pp) | `K03, K06, R6_06` |
| 移动跨步操作（货架 + 家居） | 6（含盲测 0） | 0/6 (0.0%) | 6/6 (100.0%, +100.0 pp) | 无 |
| 工业工厂工位 | 5（含盲测 0） | 2/5 (40.0%) | 5/5 (100.0%, +60.0 pp) | 无 |
| 产线物理传送带 | 5（含盲测 0） | 0/5 (0.0%) | 4/5 (80.0%, +80.0 pp) | `L01` |
| 居家日常整理 | 6（含盲测 1） | 0/6 (0.0%) | 3/6 (50.0%, +50.0 pp) | `H02, H03, U02` |
| **合计** | **62（含盲测 12）** | **11/62 (17.7%)** | **52/62 (83.9%, +66.1 pp)** | **共 10 例** |

### 2.2 按 6 种机器人类型分类

| 机器人类型 | 场景数 | 旧版基线 | 本版（默认配置） | 本版总通过 | 专属控制模块 |
|---|---:|---:|---:|---:|---|
| Franka 7 轴单臂 | 10 | 3/10 (30.0%) | 7/10 (70.0%) | 8/10 (80.0%, +50.0 pp) | `control/embodiment_ik/franka_panda.py` |
| AgileX Piper 6 轴单臂 | 4 | 0/4 (0.0%) | 4/4 (100.0%) | 4/4 (100.0%, +100.0 pp) | `control/embodiment_ik/six_dof_arm.py` |
| AgileX Piper 6 轴双臂 | 2 | 1/2 (50.0%) | 2/2 (100.0%) | 2/2 (100.0%, +50.0 pp) | `control/embodiment_ik/dual_arm.py` |
| SO-101 5 轴机械臂 | 5 | 2/5 (40.0%) | 4/5 (80.0%) | 5/5 (100.0%, +60.0 pp) | `control/embodiment_ik/six_dof_arm.py` |
| ALOHA 固定双臂 | 5 | 0/5 (0.0%) | 4/5 (80.0%) | 4/5 (80.0%, +80.0 pp) | `control/embodiment_ik/dual_arm.py` |
| Unitree G1 人形（二指/三指/移动） | 36 | 5/36 (13.9%) | 25/36 (69.4%) | 29/36 (80.6%, +66.7 pp) | `control/embodiment_ik/g1_humanoid.py` |

### 2.3 已知限制与下一阶段计划

- **评测范围**：52/62（83.9%）衡量的是物理稳定（穿透 `<= 5 mm`、静置 3 秒不晃动、末尾不粘手）与目标位置/容器装入达标，目前未启用大模型看图打分；有 6 个常规场景（`E06, HM2, K02, K08, R6_03, ep052`）修正了有误的目标点高度/绑定，12 个盲测场景零修改。
- **未通过的 10 个场景**：主要分为上游建场几何问题（洗衣机未挖空 `H03`、门没建铰链 `U02`、挡板/槽位过窄 `L01/K03/R6_06`）、目标绑定歧义（`K06/U07`），以及硬体无法拟合软体（被子 `H02`、线缆 `E03`、软玩偶 `R6_04`）。
- **下一阶段**：轮式可移动底座（如 Mobile ALOHA / 轮式单双臂）以及布料折叠、软被子、软玩偶和柔性线缆（MuJoCo `flexcomp` 软体）将在下一阶段统一扩展。

---

## 三、旧版目录迁移对照

| 旧版（`real2sim_npu/` 1214 版） | 新版（`real2sim_npu/` v6） | 用途 |
|---|---|---|
| `server.py` / `start_sam3_card3.sh` | `services/foundation.py`, `services/start_sam3.sh`, `services/preflight.py` | NPU 感知服务与健康检查 |
| `real2scene_22tools_server.py` / `repro_1214/*` | `stage1_builder/*` | 从实拍视频建 3D 场景 |
| `sim_control_server.py` | `src/real2sim/control/` | 按机型控制库 + 教师求解 + 兼容纯视觉接口 |
| `eval_independent_controller.py` / `make_3col_video.py` | `src/real2sim/eval/isolated_verify.py`, `robot_eye_renderer.py` | 物理复验与三视角渲染 |
| 零散脚本 | `src/real2sim/cli.py`（`real2sim` 命令） | 统一命令行入口 |

---

## 四、测试验证与资产放置

- **自动化检查**：18/18 单元测试与集成测试通过（Python 3.10 / 3.11 兼容），NPU 服务离线自检通过，物理校验器 `isolated_verify.py` 逐字节未改动，已通过多轮独立代码审查（0 阻塞项）。
- **共享盘大文件资产**：本 PR 仅包含代码、文档与轻量预览动图；62 个场景完整文件（含中英文任务指令 `task_meta.json`、目标判定 `vision_spec.json`、本地化 `scene.xml` 与网格、52 条通过轨迹/报告/三视角视频）、机器人模型（Unitree G1 Dex1 + 71 份 Stage-1 机械臂资产）及 6 构型测试夹具已按共享盘规范同步至 `/mnt/sfs_steward/real2sim_npu_v6/`（共 `6,460` 份常规文件、`2.19 GiB`，62/62 ARM64 MuJoCo 4.1.0 编译通过、18/18 ARM64 集成测试通过，附 `manifest.json` + `manifest.sha256` 且 `sha256sum -c` 全量校验通过），供挂载共享盘的团队机器直接使用。
