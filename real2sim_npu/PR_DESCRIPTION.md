# Real2Sim v6：统一多机器人端到端框架（`real2sim_npu/`，75 场景 · 8 种机器人 · Universal Lite 零真值实测）

本 PR 用全新整理的 `real2sim_npu/` 替换旧版 `real2sim_npu/`（仅支持 2 种桌面臂、6 个场景）。新版统一支持 **8 种机器人（新增轮式双臂 AgileX Cobot Magic 与轮式单臂 Mobile Panda）、7 大真实场景类别、共 75 个场景**，并原生打通 **Steward Universal Lite（`2d42f422`）零真值在线学生控制端口**：

- **视频建 3D 场景**：保留昇腾 NPU 感知服务（SAM3 + Hunyuan3D + 深度估计 + 物体分类）与 22 工具视频建场器。
- **自动修画面与物理升级**：自动修相机/光照/多余家具；支持一键换装官方 G1 二指平行夹爪、把静止传送带升级成可真实转动的物理滚筒、纯视觉提亮画面（零物理改动）；新增自带头/腕部 RGB-D 相机与纯接触指垫的轮式移动机器人程序化构建器（`mobile_robot_assets.py`）。
- **按 8 种机器人拆分的专属控制 + Universal Lite 零真值桥接**：按机型拆分为 Franka 7 轴、Piper 6 轴单/双臂、SO-101 5 轴、ALOHA 固定双臂、Unitree G1 人形（二指/三指 + 移动步态）以及全新轮式可移动底座（`mobile_base.py`：原生平面底座驱动 + 升降 + 机械臂协同，零瞬移）；同时提供零真值泄漏的 `universal_lite_bridge.py`（`real2sim serve-lite`），直接对接未修改的 Steward Universal Lite 升级分支（`feat/robocasa-se3-bridge-lite` @ `2d42f422`）。
- **统一物理复验与三视角录屏**：所有教师模式与 Universal Lite 学生模式轨迹均在 Ascend ARM64（`aarch64` · MuJoCo 4.1.0）上通过同一套锁死的物理校验器 `isolated_verify.py` 独立复验（穿透 `<= 5 mm`、放手静置 3 秒漂移 `<= 3 mm`、末尾不粘手）。

![按 8 种机器人类型与 7 大场景分类评测对比](docs/media/fig1_benchmark_overview.jpg)

![8 种机器人与全场景均衡实测画廊](docs/media/fig2_scene_taxonomy_gallery.jpg)

---

## 一、分构型实拍 vs 仿真视频效果直览

> 下面自动循环动图直接取自 ARM64 复验通过的真实渲染视频（左：实拍原视频｜中：仿真主视角｜右：仿真第三视角或机器人随身视角），覆盖 **轮式可移动底座（含 Universal Lite 零真值在线控制）/ 单臂 / 双臂 / 双足人形**：

### 1. 轮式可移动底座 & Steward Universal Lite（`2d42f422`）零真值在线控制（新增）
- AgileX Cobot Magic 轮式双臂 · 灶台移黑煎锅（`M01` 轮式底座跨地面驶近灶台 + 随身头部视角，穿透 `1.75 mm`）：
![轮式双臂 Cobot Magic M01 演示](docs/media/demo_13_mobile_M01_cobot.gif)

- AgileX Cobot Magic 轮式双臂 · 餐厅推椅入桌下（`M04` 轮式底座驶近餐椅并归位桌下，穿透 `0.51 mm`）：
![轮式双臂 Cobot Magic M04 演示](docs/media/demo_14_mobile_M04_chair.gif)

- Mobile Panda 轮式单臂 · **Steward Universal Lite 零真值在线学生控制**（`M06` 冰箱旁绿盒装入托盘，纯 RGB-D + SAM3 + 腕部触觉，误差 `3.14 mm`、穿透 `2.34 mm`）：
![Mobile Panda M06 Universal Lite 零真值学生演示](docs/media/demo_15_mobile_M06_ulite_student.gif)

- Mobile Panda 轮式单臂 · **Steward Universal Lite 零真值在线学生控制**（`M07` 灶台红块从白盘移放木托盘，误差 `5.94 mm`、穿透 `3.18 mm`）：
![Mobile Panda M07 Universal Lite 零真值学生演示](docs/media/demo_16_mobile_M07_ulite_student.gif)

### 2. 单臂机械臂（Franka / Piper / SO-101）
- Franka 7 轴 · 厨房灶台提水壶（`A01` 抓提青色水壶移至水槽台面，误差 `2.38 mm`、穿透 `0.90 mm`）：
![Franka 单臂 A01 演示](docs/media/demo_17_single_A01_franka.gif)

- Franka 7 轴 · 桌面抓取（`ep091` 积木入蓝杯 + 随身腕部视角）：
![Franka 单臂 ep091 演示](docs/media/demo_05_tabletop_ep091_franka.gif)

- AgileX Piper 6 轴 · 盲测分拣（`U09` 双绿瓶依次放入纸箱，穿透 `1.09 mm`）：
![Piper 单臂 U09 演示](docs/media/demo_10_single_U09_piper.gif)

- SO-101 5 轴 · 盲测餐具（`U11` 抓香蕉放蓝盘，误差 `0.13 mm`）：
![SO-101 机械臂 U11 演示](docs/media/demo_08_unseen_U11_so101.gif)

### 3. 双臂机械臂（ALOHA / Piper 双臂）
- AgileX Piper 6 轴双臂 · 工业装配工位（`A04` 黄色装配块入蓝色夹具，穿透 `2.03 mm`）：
![Piper 双臂 A04 演示](docs/media/demo_18_dual_A04_piper.gif)

- ALOHA 固定双臂 · 盲测餐具（`U08` 移白碗到粉垫，穿透 `1.91 mm`）：
![ALOHA 双臂 U08 演示](docs/media/demo_07_unseen_U08_aloha.gif)

- ALOHA 固定双臂 · 厨房桌面（`E04` 抓放花纹水杯，穿透 `1.03 mm`）：
![ALOHA 双臂 E04 演示](docs/media/demo_11_dual_E04_aloha.gif)

- AgileX Piper 6 轴双臂 · 桌面抓取（`R6_10` 桌面红块抓取，静置漂移 `0.00 mm`）：
![Piper 双臂 R6_10 演示](docs/media/demo_12_dual_R6_10_piper.gif)

### 4. 双足人形与产线操作（Unitree G1）
- Unitree G1 二指夹爪 · 产线物理传送带（`L02` 106 根滚筒实转运鞋装箱，穿透 `2.64 mm`）：
![Unitree G1 产线传送带 L02 演示](docs/media/demo_02_conveyor_L02_rollers.gif)

- Unitree G1 移动人形 · 移动工厂（`FM2` 走到货架前上层取银罐放中层，穿透 `2.18 mm`）：
![Unitree G1 移动工厂 FM2 演示](docs/media/demo_03_factory_FM2_walk.gif)

<details>
<summary>展开查看更多实测演示（Franka ep052 / Piper 桌面 piper_pink / G1 厨房 K02 / G1 移动家务 HM1）</summary>

- Franka 7 轴 · 厨房水槽 `ep052`（水槽取银勺放沥水架，穿透 `1.04 mm`）：
![Franka 单臂 ep052 演示](docs/media/demo_09_single_ep052_franka.gif)

- AgileX Piper 桌面分拣 `piper_pink`（紫盘取粉块 + 随身腕部视角）：
![Piper 机械臂 piper_pink 演示](docs/media/demo_06_tabletop_piper_pink.gif)

- 厨房二指夹爪 `K02`（换装官方 Dex1 二指夹爪，绕开主相机不遮挡，时长 `31.0s`，穿透 `2.87 mm`）：
![厨房 K02 演示](docs/media/demo_01_kitchen_K02_dex1.gif)

- 移动家务 `HM1`（G1 跨步到鞋架移鞋入下层 + 第三视角防穿墙，穿透 `1.79 mm`）：
![移动家务 HM1 演示](docs/media/demo_04_home_HM1_shoe.gif)

</details>

---

## 二、75 个场景分类与教师模式实测结果

- **总计**：**65/75（86.7%，较旧版 11/75 = 14.7% 提升 +72.0 pp）**；其中默认任务配置直接通过 **59/75（78.7%）**，另 6 个既有开发场景修正有误的目标高度/绑定点后通过。
- **分区**：既有开发集 **42/50（84.0%，+70.0 pp）**；代码锁死后的未见盲测留出集 **10/12（83.3%，+50.0 pp，零修改）**；新增轮式移动底座与单/双臂扩展集 **13/13（100.0%，+100.0 pp，零修改）**。完整逐条记录见 `docs/benchmark_scoreboard_75.json`。

### 2.1 按 7 大真实应用场景分类

| 场景类别 | 场景数（含盲测） | 旧版基线 | 本版通过 | 未通过场景 |
|---|---:|---:|---:|---|
| 桌面抓取与分拣 | 25（含盲测 8） | 7/25 (28.0%) | 22/25 (88.0%, +60.0 pp) | `R6_04, E03, U07` |
| 厨房与餐具操作 | 19（含盲测 3） | 2/19 (10.5%) | 16/19 (84.2%, +73.7 pp) | `K03, K06, R6_06` |
| **轮式移动底座操作（新增）** | **8（M01–M08）** | **0/8 (0.0%)** | **8/8 (100.0%, +100.0 pp)** | 无 |
| 双足人形移动跨步（货架 + 家居） | 6（FM1–FM3, HM1–HM3） | 0/6 (0.0%) | 6/6 (100.0%, +100.0 pp) | 无 |
| 工业工厂工位 | 6（含新增 A04） | 2/6 (33.3%) | 6/6 (100.0%, +66.7 pp) | 无 |
| 产线物理传送带 | 5（含盲测 0） | 0/5 (0.0%) | 4/5 (80.0%, +80.0 pp) | `L01` |
| 居家日常整理 | 6（含盲测 1） | 0/6 (0.0%) | 3/6 (50.0%, +50.0 pp) | `H02, H03, U02` |
| **合计** | **75（含盲测 12）** | **11/75 (14.7%)** | **65/75 (86.7%, +72.0 pp)** | **共 10 例** |

### 2.2 按 8 种机器人类型分类

| 机器人类型 | 场景数 | 旧版基线 | 本版（默认配置） | 本版总通过 | 专属控制模块 |
|---|---:|---:|---:|---:|---|
| Franka 7 轴单臂 | 12 | 3/12 (25.0%) | 9/12 (75.0%) | 10/12 (83.3%, +58.3 pp) | `control/embodiment_ik/franka_panda.py` |
| AgileX Piper 6 轴单臂 | 5 | 0/5 (0.0%) | 5/5 (100.0%) | 5/5 (100.0%, +100.0 pp) | `control/embodiment_ik/six_dof_arm.py` |
| AgileX Piper 6 轴双臂 | 3 | 1/3 (33.3%) | 3/3 (100.0%) | 3/3 (100.0%, +66.7 pp) | `control/embodiment_ik/dual_arm.py` |
| SO-101 5 轴机械臂 | 5 | 2/5 (40.0%) | 4/5 (80.0%) | 5/5 (100.0%, +60.0 pp) | `control/embodiment_ik/six_dof_arm.py` |
| ALOHA 固定双臂 | 6 | 0/6 (0.0%) | 5/6 (83.3%) | 5/6 (83.3%, +83.3 pp) | `control/embodiment_ik/dual_arm.py` |
| **AgileX Cobot Magic 轮式双臂（新增）** | **5** | **0/5 (0.0%)** | **5/5 (100.0%)** | **5/5 (100.0%, +100.0 pp)** | `control/embodiment_ik/mobile_base.py` |
| **Mobile Panda 轮式单臂（新增）** | **3** | **0/3 (0.0%)** | **3/3 (100.0%)** | **3/3 (100.0%, +100.0 pp)** | `control/embodiment_ik/mobile_base.py` |
| Unitree G1 人形（二指/三指/移动） | 36 | 5/36 (13.9%) | 25/36 (69.4%) | 29/36 (80.6%, +66.7 pp) | `control/embodiment_ik/g1_humanoid.py` |

---

## 三、Steward Universal Lite（`2d42f422`）零真值在线学生模式实测

通过零侵入、零真值泄漏的 `src/real2sim/control/universal_lite_bridge.py` 直接对接未修改的 Steward Universal Lite 通用升级分支（`feat/robocasa-se3-bridge-lite` @ `2d42f422`，`STEWARD_EGO_ENGINE=universal_lite`、`STEWARD_ASSEMBLY_PROFILE=off`、`STEWARD_RUNTIME_PLUGINS=1`），覆盖 `robocasa` / `libero` / `robotwin` 三大协议在 6 个真实重建场景上纯视觉+本体感知+纯物理 `ee_contact` 实跑，并经同一份锁死 `isolated_verify.py` 独立复验（明细见 `docs/universal_lite_student_eval.json`）：

| 场景 | Steward 协议 / 机器人 | 零真值端口状态 | 锁死物理校验器严格通过 | 穿透 / 3s 漂移 / 末尾接触 | 目标误差 / 位移 |
|---|---|---|---|---|---|
| `M06` | `robocasa` · Mobile Panda 轮式单臂 | `success` | **通过** | `2.34 mm` / `0.00 mm` / `0` | `3.14 mm` / `302.9 mm` |
| `M07` | `robocasa` · Mobile Panda 轮式单臂 | `success` | **通过** | `3.18 mm` / `0.00 mm` / `0` | `5.94 mm` / `305.5 mm` |
| `M08` | `robocasa` · Mobile Panda 轮式单臂 | `agent_done` | **通过** | `3.45 mm` / `0.00 mm` / `0` | `48.88 mm` / `251.8 mm` |
| `ep091` | `libero` · Franka 7 轴单臂 | `success`（`1.36 mm`） | 未通过（触发早停未松爪撤臂） | `8.54 mm` / `2.84 mm` / `32` | `1.36 mm` / `224.7 mm` |
| `A01` | `libero` · Franka 7 轴单臂 | `agent_done` | 未通过（`98.9 mm` / 穿透 `6.41 mm`） | `6.41 mm` / `0.00 mm` / `0` | `98.92 mm` / `292.4 mm` |
| `A04` | `robotwin` · Piper 6 轴双臂 | `timeout` | 未通过（未夹起） | `4.06 mm` / `0.00 mm` / `0` | `215.41 mm` / `0.0 mm` |

- **轮式移动底座（`robocasa`）零真值严格通过**：**3/3（100.0%）**；全 6 场景零真值严格通过 **3/6（50.0%）**，任务几何到位 **4/6（66.7%）**。

---

## 四、旧版目录迁移对照

| 旧版（`real2sim_npu/` 1214 版） | 新版（`real2sim_npu/` v6） | 用途 |
|---|---|---|
| `server.py` / `start_sam3_card3.sh` | `services/foundation.py`, `services/start_sam3.sh`, `services/preflight.py` | NPU 感知服务与健康检查 |
| `real2scene_22tools_server.py` / `repro_1214/*` | `stage1_builder/*` | 从实拍视频建 3D 场景 |
| `sim_control_server.py` | `src/real2sim/control/` | 按 8 机型控制库 + 教师求解 + Steward Universal Lite 零真值端口桥接 |
| `eval_independent_controller.py` / `make_3col_video.py` | `src/real2sim/eval/isolated_verify.py`, `robot_eye_renderer.py` | 统一物理复验与三视角渲染 |
| 零散脚本 | `src/real2sim/cli.py`（`real2sim` 命令，含 `serve-lite`） | 统一命令行入口 |

---

## 五、测试验证、共享盘资产与下一阶段计划

- **自动化检查**：在设置 `REAL2SIM_BENCH_FIXTURE_ROOT` + `REAL2SIM_REQUIRE_BENCH_FIXTURES=1` + `STEWARD_SRC` + `REAL2SIM_REQUIRE_STEWARD_INTEROP=1` + `REAL2SIM_EXPECTED_STEWARD_COMMIT=2d42f422`（强制零跳过，且 Git 提交检查失败即报错）下，全部 **31/31** 单元测试与集成测试在本地 x86 与 Ascend ARM64 均 100% 通过（覆盖 8 种机器人构型、轮式底座驱动+纯接触抓放、无头 CLI `serve-lite` OSMesa 渲染与 RGB-D 出图、自动恢复 `keyframe` 的 `serve-lite -> verify` 闭环、6-DoF 运动学可达网格、原子指令校验、Steward Universal Lite 三协议 `Rig` 初态与运动态 `< 1e-6 m` 相机对齐及端到端运行）；无外部夹具与 Steward 源码的独立 CI 环境下核心 27 项全通过并显式跳过 4 项外部联调/夹具用例。NPU 服务离线自检通过，物理校验器 `isolated_verify.py` 逐字节未改动，已通过多轮独立代码安全与合规审查（0 阻塞项）。
- **共享盘大文件资产**：本 PR 仅包含代码、文档与轻量预览动图；完整 75 场景大文件（含中英文任务指令 `task_meta.json`、目标判定 `vision_spec.json`、本地化 `scene.xml` 与网格、65 条通过轨迹/报告/三视角视频）、6 场 Universal Lite 零真值学生录屏与复验报告、机器人模型（Unitree G1 Dex1 + 71 份 Stage-1 机械臂资产）及 8 构型测试夹具已按共享盘规范同步至 `/mnt/sfs_steward/real2sim_npu_v6/`（共 `6,906` 份清单校验文件 + 2 份清单索引共 `6,908` 份常规文件、`2.32 GiB`，75/75 ARM64 MuJoCo 4.1.0 编译通过，附 `manifest.json` + `manifest.sha256` 且双机 `sha256sum -c` 100% 校验通过）。
- **下一阶段计划**：布料折叠、软被子（`H02`）、软玩偶（`R6_04`）与柔性线缆（`E03`）等软体交互场景将在下一阶段通过 MuJoCo `flexcomp` 软体仿真统一接入。
