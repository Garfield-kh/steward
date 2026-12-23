# Steward Real2Sim v6（`real2sim_npu/`）

用于替换旧版 `real2sim_npu/`（仅支持 2 种桌面臂、6 个场景）。新版统一支持 **8 种机器人（含轮式可移动底座单双臂）、7 大真实场景类别、共 75 个场景**，并原生打通 **Steward Universal Lite（`2d42f422`）零真值在线学生控制端口**，把「视频建 3D 场景 -> 自动修画面与提亮 -> 替换真实夹爪/物理滚筒传送带 -> 按机器人拆分的专属控制（教师模式 + Universal Lite 零真值学生模式） -> 统一物理复验与三视角渲染」串成一条干净流水线。

![按 8 种机器人类型与 7 大场景分类评测对比](docs/media/fig1_benchmark_overview.jpg)

![8 种机器人与全场景均衡实测画廊](docs/media/fig2_scene_taxonomy_gallery.jpg)

---

## 一、分构型实拍 vs 仿真动态演示

每条对比视频均为三联画面（左：实拍原视频｜中：仿真主视角｜右：仿真第三视角或机器人随身视角），按 **轮式可移动底座（含 Universal Lite 零真值学生）/ 单臂 / 双臂 / 双足人形** 清晰分组：

### 1. 轮式可移动底座与 Steward Universal Lite 零真值在线控制（新增）
- AgileX Cobot Magic 轮式双臂 · 灶台移黑煎锅（`M01` 轮式底座跨地面驶近灶台 + 随身头部视角，穿透 `1.75 mm`）：
![轮式双臂 Cobot Magic M01 演示](docs/media/demo_13_mobile_M01_cobot.gif)

- AgileX Cobot Magic 轮式双臂 · 餐厅推椅入桌下（`M04` 轮式底座驶近餐椅并归位桌下，穿透 `0.51 mm`）：
![轮式双臂 Cobot Magic M04 演示](docs/media/demo_14_mobile_M04_chair.gif)

- Mobile Panda 轮式单臂 · **Steward Universal Lite（`2d42f422`）零真值在线学生控制**（`M06` 冰箱旁绿盒装入托盘，仅靠 RGB-D + SAM3 + 腕部触觉完成，误差 `3.14 mm`、穿透 `2.34 mm`）：
![Mobile Panda M06 Universal Lite 零真值学生演示](docs/media/demo_15_mobile_M06_ulite_student.gif)

- Mobile Panda 轮式单臂 · **Steward Universal Lite（`2d42f422`）零真值在线学生控制**（`M07` 灶台红块从白盘移放木托盘，误差 `5.94 mm`、穿透 `3.18 mm`）：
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

- 厨房二指夹爪 `K02`（换装官方 Dex1 二指平行夹爪，绕开主相机不遮挡，时长 `31.0s`，穿透 `2.87 mm`）：
![厨房 K02 演示](docs/media/demo_01_kitchen_K02_dex1.gif)

- 移动家务 `HM1`（G1 跨步到鞋架移鞋入下层 + 第三视角防穿墙，穿透 `1.79 mm`）：
![移动家务 HM1 演示](docs/media/demo_04_home_HM1_shoe.gif)

</details>

---

## 二、75 个场景分类与实测结果

全部通过结果均在 Ascend ARM64（`aarch64` · MuJoCo 4.1.0）上由同一份锁死的物理校验器 `isolated_verify.py` 独立复验（穿透 `<= 5 mm`、放手静置 3 秒漂移 `<= 3 mm`、末尾不粘手），完整逐条清单见 `docs/benchmark_scoreboard_75.json`。

- **总计（教师模式基准）**：**65/75（86.7%，较旧版 11/75 = 14.7% 提升 +72.0 pp）**；其中不改任务配置直接通过 **59/75（78.7%）**，另 6 个既有开发场景修正有误的目标高度/绑定点后通过。
- **分区表现**：既有开发集 **42/50（84.0%，+70.0 pp）**；未见盲测留出集 **10/12（83.3%，+50.0 pp，零修改）**；新增轮式移动底座与单/双臂扩展集 **13/13（100.0%，+100.0 pp，全零修改）**。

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
| Franka 7 轴单臂 | 12 | 3/12 (25.0%) | 9/12 (75.0%) | 10/12 (83.3%, +58.3 pp) | `franka_panda.py` |
| AgileX Piper 6 轴单臂 | 5 | 0/5 (0.0%) | 5/5 (100.0%) | 5/5 (100.0%, +100.0 pp) | `six_dof_arm.py` |
| AgileX Piper 6 轴双臂 | 3 | 1/3 (33.3%) | 3/3 (100.0%) | 3/3 (100.0%, +66.7 pp) | `dual_arm.py` |
| SO-101 5 轴机械臂 | 5 | 2/5 (40.0%) | 4/5 (80.0%) | 5/5 (100.0%, +60.0 pp) | `six_dof_arm.py` |
| ALOHA 固定双臂 | 6 | 0/6 (0.0%) | 5/6 (83.3%) | 5/6 (83.3%, +83.3 pp) | `dual_arm.py` |
| **AgileX Cobot Magic 轮式双臂（新增）** | **5** | **0/5 (0.0%)** | **5/5 (100.0%)** | **5/5 (100.0%, +100.0 pp)** | `mobile_base.py` |
| **Mobile Panda 轮式单臂（新增）** | **3** | **0/3 (0.0%)** | **3/3 (100.0%)** | **3/3 (100.0%, +100.0 pp)** | `mobile_base.py` |
| Unitree G1 人形（二指/三指/移动） | 36 | 5/36 (13.9%) | 25/36 (69.4%) | 29/36 (80.6%, +66.7 pp) | `g1_humanoid.py` |

---

## 三、Steward Universal Lite（`2d42f422`）零真值在线学生模式实测

除用于验证场景可完成性与产出示范轨迹的真值教师模式外，`src/real2sim/control/universal_lite_bridge.py` 提供零侵入、零真值泄漏的 HTTP RobotPort 桥接器（支持 `robocasa` 轮式底座+6-DoF SE(3)+纯物理 `ee_contact` 触觉、`libero` 固定单臂、`robotwin` 固定双臂三大协议，并自动导出基于真实运动学可达网格的 Steward 构型文件：轮式移动底座仅导出机载相机、固定底座导出主/侧+腕部相机，在初态与底盘/关节大幅运动后均与 MuJoCo 相机外参对齐至 `< 1e-6 m`）。

直接对接未修改的 Steward Universal Lite 升级分支（`feat/robocasa-se3-bridge-lite` @ `2d42f422`，`STEWARD_EGO_ENGINE=universal_lite`、`STEWARD_ASSEMBLY_PROFILE=off`、`STEWARD_RUNTIME_PLUGINS=1`），在 6 个代表性 Real2Sim 场景上完全**零真值**实跑并经同一份锁死 `isolated_verify.py` 独立复验（明细见 `docs/universal_lite_student_eval.json`）：

| 场景 | Steward 协议 / 机器人 | 零真值学生到位情况 | 锁死物理校验器严格通过 | 穿透 / 3s 漂移 / 末尾接触 | 目标误差 / 位移 | 工具轮次 / 耗时 |
|---|---|---|---|---|---|---|
| `M06` | `robocasa` · Mobile Panda 轮式单臂 | 达标（装入托盘） | **通过** | `2.34 mm` / `0.00 mm` / `0` | `3.14 mm` / `302.9 mm` | 10 / 144.1s |
| `M07` | `robocasa` · Mobile Panda 轮式单臂 | 达标（移放木板） | **通过** | `3.18 mm` / `0.00 mm` / `0` | `5.94 mm` / `305.5 mm` | 17 / 333.6s |
| `M08` | `robocasa` · Mobile Panda 轮式单臂 | 达标（移放滴水盘） | **通过** | `3.45 mm` / `0.00 mm` / `0` | `48.88 mm` / `251.8 mm` | 28 / 358.1s |
| `ep091` | `libero` · Franka 7 轴单臂 | 达标（`1.36 mm` 到杯口） | 未通过（触发早停未松爪撤臂） | `8.54 mm` / `2.84 mm` / `32` | `1.36 mm` / `224.7 mm` | 16 / 384.7s |
| `A01` | `libero` · Franka 7 轴单臂 | 移至台面但偏离中心 | 未通过（`98.9 mm` / 穿透 `6.41 mm`） | `6.41 mm` / `0.00 mm` / `0` | `98.92 mm` / `292.4 mm` | 16 / 243.7s |
| `A04` | `robotwin` · Piper 6 轴双臂 | 超时未夹起 | 未通过 | `4.06 mm` / `0.00 mm` / `0` | `215.41 mm` / `0.0 mm` | 43 / 752.6s |

- **轮式移动底座（`robocasa`）零真值严格通过**：**3/3（100.0%）**；全 6 场景零真值严格通过 **3/6（50.0%）**，任务几何到位 **4/6（66.7%）**。
- **相机说明**：所有场景均自带机器人原生相机与场景主/侧视角相机（Cobot Magic 自带 `head_cam` + 左右腕部相机；Mobile Panda 自带 `robot0_agentview_left/right` + `robot0_eye_in_hand`；单/双臂自带 `main_cam` + `wrist_cam`，缺省腕部相机的旧场景由桥接器按零物理变动自动挂载）。

---

## 四、目录结构与快速运行

```text
real2sim_npu/
├── services/                 # NPU 感知服务（SAM3 分割 + Hunyuan3D / 深度 / 分类）
├── stage1_builder/           # 从实拍视频建 3D 场景的工具链
├── src/real2sim/
│   ├── scene/                # 视觉自修、轮式移动机器人资产（Cobot Magic / Mobile Panda）、二指夹爪替换、物理滚筒传送带、提亮
│   ├── perception/           # 自动提取目标位置与任务检查
│   ├── control/              # 按 8 种机器人拆分的专属控制（含 mobile_base.py）+ Steward Universal Lite 零真值端口桥接（universal_lite_bridge.py）
│   ├── eval/                 # 统一物理复验器（isolated_verify.py）与三视角渲染器
│   ├── rsi/                  # 轨迹诊断与防篡改校验
│   ├── pipeline/run_e2e.py   # 一键端到端主流程
│   └── cli.py                # 命令行入口 `real2sim`（含 `serve-lite`）
├── docs/                     # 演示动图、75 场景结果清单与 Universal Lite 零真值学生实测报告
└── tests/                    # 31 条自动化单元测试与集成测试（Python 3.10+）
```

```bash
# 可选安装（如需完整视频建场依赖，先安装同仓父包 steward）：
# pip install -e steward && pip install -e "real2sim_npu[stage1]"

cd real2sim_npu

# 1. 运行全部 31 条单元测试与集成测试
#    - 独立离线环境自动跑通全部 27 条核心测试（缺少外部场景夹具与 Steward 源码时显式跳过 2 项真实场景夹具测试 + 2 项跨仓联调测试）；
#    - 发布门禁零跳过模式（强制 31/31 全跑、任何跳过直接报错）：
#      REAL2SIM_BENCH_FIXTURE_ROOT=/mnt/sfs_steward/real2sim_npu_v6/benchmark_fixtures_8 \
#      REAL2SIM_REQUIRE_BENCH_FIXTURES=1 \
#      STEWARD_SRC=/path/to/steward/src \
#      REAL2SIM_REQUIRE_STEWARD_INTEROP=1 \
#      REAL2SIM_EXPECTED_STEWARD_COMMIT=2d42f422 \
#      PYTHONPATH=src:src/real2sim python3 -B -W error -m unittest discover -s tests -v
PYTHONPATH=src:src/real2sim python3 -B -W error -m unittest discover -s tests -v

# 2. 检查任意 Real2Sim 场景的机器人构型、可用相机与可行性
PYTHONPATH=src:src/real2sim python3 -m real2sim.cli inspect /path/to/scene.xml

# 3. 将任意 Real2Sim 场景暴露给 Steward Universal Lite 零真值学生控制
PYTHONPATH=src:src/real2sim python3 -m real2sim.cli serve-lite \
  --scene-xml /path/to/scene.xml \
  --vision-json /path/to/vision_spec.json \
  --group auto --port 18888 --out /tmp/ulite_out \
  --write-profile-dir /path/to/steward/embodiments/generated

# 4. 对任意输出轨迹运行锁死物理校验与三视角录屏
PYTHONPATH=src:src/real2sim python3 -m real2sim.cli verify \
  /path/to/scene.xml /path/to/ctrl.npz /tmp/verify_out \
  --vision-json /path/to/vision_spec.json --robot-eye
```

---

## 五、共享盘大文件资产与已知限制

- **共享盘资产包**：完整 75 场景模型、网格、任务说明、65 条通过轨迹与三视角视频、8 构型测试夹具（含轮式双臂/轮式单臂）、Unitree G1 Dex1 与 Stage-1 机械臂资产，以及 6 场 Universal Lite 零真值学生录屏与校验报告，已按团队共享盘规范打包至 `/mnt/sfs_steward/real2sim_npu_v6/`（共 `6,906` 份清单校验文件 + 2 份清单索引共 `6,908` 份常规文件、`2.32 GiB`，75/75 ARM64 MuJoCo 4.1.0 编译通过、`sha256sum -c manifest.sha256` 双机 100% 校验通过）。
- **下一阶段计划**：当前剩余 10 例未通过场景主要来自上游硬体建场几何限制（未挖空滚筒 `H03`、无铰链门 `U02`、过窄槽位 `L01/K03/R6_06`）与软体对象（被子 `H02`、线缆 `E03`、软玩偶 `R6_04`）；布料折叠与软体仿真（MuJoCo `flexcomp`）将在下一阶段统一接入。
