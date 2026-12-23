# Steward Real2Sim v6（`real2sim_npu/`）

用于替换旧版 `real2sim_npu/`（仅支持 2 种桌面臂、6 个场景）。新版统一支持 **6 种机器人、6 大真实场景类别、共 62 个场景**，把「视频建 3D 场景 -> 自动修画面与提亮 -> 替换真实夹爪/物理滚筒传送带 -> 按机器人拆分的专属控制 -> 物理复验与三视角渲染」串成一条干净流水线。

![按 6 种机器人类型与 6 大场景分类评测对比](docs/media/fig1_benchmark_overview.jpg)

![6 种机器人与全场景均衡实测画廊](docs/media/fig2_scene_taxonomy_gallery.jpg)

---

## 一、分构型实拍 vs 仿真动态演示

每条对比视频均为三联画面（左：实拍原视频｜中：仿真主视角｜右：仿真第三视角或随身腕部视角），按 **单臂 / 双臂 / 人形与移动操作** 清晰分组：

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

- 厨房二指夹爪 `K02`（换装官方 Dex1 二指平行夹爪，绕开主相机不遮挡，时长 `31.0s`，穿透 `2.87 mm`）：
![厨房 K02 演示](docs/media/demo_01_kitchen_K02_dex1.gif)

- 移动家务 `HM1`（G1 跨步到鞋架移鞋入下层 + 第三视角防穿墙，穿透 `1.79 mm`）：
![移动家务 HM1 演示](docs/media/demo_04_home_HM1_shoe.gif)

</details>

> 说明：当前 62 个基准场景里的移动任务为 6 个双足人形移动场景（移动工厂 3 个 + 移动家务 3 个，6/6 全部通过）；轮式可移动底座（如 Mobile ALOHA / 轮式单双臂）目前尚未包含在这批样本中，后续和软体仿真一起在下一阶段接入。

---

## 二、62 个场景分类与实测结果

全部通过结果均在 Ascend ARM64（`aarch64` · MuJoCo 4.1.0）上独立复验（穿透 `<= 5 mm`、放手静置 3 秒漂移 `<= 3 mm`、末尾不粘手），原始记录见 `docs/benchmark_scoreboard_62.json`。

- **总计**：**52/62（83.9%，较旧版 17.7% 提升 +66.1 pp）**；其中不改任务配置直接通过 **46/62（74.2%）**，另 6 个常规场景修正有误的目标高度/绑定点后通过。
- **开发集 vs 盲测留出集**：常规开发测试集 50 个通过 **42/50（84.0%，+70.0 pp）**；代码锁死后的未见盲测留出集 12 个通过 **10/12（83.3%，+50.0 pp，零修改）**。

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
| Franka 7 轴单臂 | 10 | 3/10 (30.0%) | 7/10 (70.0%) | 8/10 (80.0%, +50.0 pp) | `franka_panda.py` |
| AgileX Piper 6 轴单臂 | 4 | 0/4 (0.0%) | 4/4 (100.0%) | 4/4 (100.0%, +100.0 pp) | `six_dof_arm.py` |
| AgileX Piper 6 轴双臂 | 2 | 1/2 (50.0%) | 2/2 (100.0%) | 2/2 (100.0%, +50.0 pp) | `dual_arm.py` |
| SO-101 5 轴机械臂 | 5 | 2/5 (40.0%) | 4/5 (80.0%) | 5/5 (100.0%, +60.0 pp) | `six_dof_arm.py` |
| ALOHA 固定双臂 | 5 | 0/5 (0.0%) | 4/5 (80.0%) | 4/5 (80.0%, +80.0 pp) | `dual_arm.py` |
| Unitree G1 人形（二指/三指/移动） | 36 | 5/36 (13.9%) | 25/36 (69.4%) | 29/36 (80.6%, +66.7 pp) | `g1_humanoid.py` |

> 注：以上通过率均指物理稳定与目标位置/容器装入达标，暂未接入大模型自动看图打分；布料折叠、软被子（`H02`）、软玩偶（`R6_04`）、线缆（`E03`）等软体任务计划在下一阶段通过 MuJoCo 软体（`flexcomp`）支持。

---

## 三、目录结构与快速运行

```text
real2sim_npu/
├── services/                 # NPU 感知服务（SAM3 分割 + Hunyuan3D / 深度 / 分类）
├── stage1_builder/           # 从实拍视频建 3D 场景的工具链
├── src/real2sim/
│   ├── scene/                # 视觉自修、二指夹爪替换、物理滚筒传送带、纯视觉提亮、场景体检
│   ├── perception/           # 自动提取目标位置与任务检查
│   ├── control/              # 按机器人拆分的专属运动控制（G1 / Franka / Piper / SO-101 / ALOHA）+ 兼容纯视觉接口
│   ├── eval/                 # 统一物理复验器（isolated_verify.py）与三视角渲染器
│   ├── rsi/                  # 轨迹诊断与防篡改校验
│   ├── pipeline/run_e2e.py   # 一键端到端主流程
│   └── cli.py                # 命令行入口 `real2sim`
├── docs/                     # 演示图/动图与 62 场景结果清单
└── tests/                    # 18 条自动化测试（Python 3.10+）
```

```bash
# 可选安装（如需完整视频建场依赖，先安装同仓父包 steward）：
# pip install -e steward && pip install -e "real2sim_npu[stage1]"

cd real2sim_npu

# 1. 运行全套单测
PYTHONPATH=src:src/real2sim python3 -B -W error -m unittest discover -s tests -v

# 2. 检查任意场景（识别机器人类型、传送带、可行性）
PYTHONPATH=src python3 -B -m real2sim.cli inspect /path/to/scene.xml

# 3. 自动升级场景（物理滚筒传送带 + 可选 G1 二指夹爪替换 + 纯视觉提亮）
PYTHONPATH=src python3 -B -m real2sim.cli upgrade /path/to/stage1_scene /path/to/out_scene

# 4. 物理复验与三视角视频渲染
PYTHONPATH=src python3 -B -m real2sim.cli verify /path/to/scene.xml /path/to/ctrl.npz /path/to/out --robot-eye

# 5. 一键端到端运行（支持已有场景或原始视频；`--run-teacher` 默认复用本机已配置的 `codex` CLI 模型，也可用 `REAL2SIM_TEACHER_MODEL` 指定）
PYTHONPATH=src python3 -B -m real2sim.cli run --from-scene /path/to/scene_dir /path/to/out --run-teacher
PYTHONPATH=src python3 -B -m real2sim.cli run --from-video /path/to/video.mp4 /path/to/out

# 6. 检查 NPU 感知服务状态
PYTHONPATH=src python3 -B -m real2sim.cli preflight existing
```

---

## 四、共享盘完整资产包（62 场景 + 机器人 + 测试夹具）

为保持代码仓库轻量，大体积 3D 场景网格、机器人资产和复验视频统一放在共享存储 `/mnt/sfs_steward/real2sim_npu_v6/`（带 `manifest.json` 和 `manifest.sha256` 校验清单，常规文件、全局可读）：

- `scenes_62/<scene_id>/`：全部 62 个场景的独立本地化 `scene/`（含 `scene.xml` 与 `assets/`，零绝对路径硬编码）、`task_meta.json`（中英文任务指令、场景与机器人分类、开发/盲测划分与评测指标）、`vision_spec.json`（目标与成功判定配置），以及 52 个通过场景的 `verify/`（`ctrl.npz` 参考轨迹、`verify_report.json` 复验报告与三视角 MP4）。
- `robots/unitree_g1_dex1/` 与 `robots/stage1_panda_piper/`：官方 Unitree G1 Dex1 二指夹爪模型及 Stage-1 机械臂资产（带 `workspace.sha256` 校验）。
- `benchmark_fixtures_6/`：6 种机器人构型集成测试夹具，在共享盘环境下直接运行：

```bash
cd real2sim_npu
REAL2SIM_BENCH_FIXTURE_ROOT=/mnt/sfs_steward/real2sim_npu_v6/benchmark_fixtures_6 \
  PYTHONPATH=src:src/real2sim python3 -B -W error -m unittest discover -s tests -v
```
