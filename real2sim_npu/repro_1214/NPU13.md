# npu-13 上的 1214 复现资源

2026-12-17 17:36 SGT 只读复核。仓库目录为 `real2sim_npu/`，已有服务继续读取名为 `real2scene_npu13` 的数据目录，保留该路径。以下路径仅供有权限的同学在 npu-13 设置环境变量。代码从环境变量取值，不固定部署账号。请使用自己的账号和输出目录。

```bash
# 在仓库根目录运行
export REAL2SIM_DEPLOY_HOME=/data/home/g00826954
H="$REAL2SIM_DEPLOY_HOME"
P="$H/projects/real2scene_npu13"
S="$PWD/real2sim_npu/repro_1214"
```

| 资源 | npu-13 当前路径 | 核验情况 |
| --- | --- | --- |
| Franka1、2、3 | `$P/cleanroom/videos/` 下的 `ar2s_ep_091_real.mp4`、`ar2s_ep_052_real.mp4`、`ar2s_ep_089_real.mp4` | 依次对应，原片哈希 3/3 一致 |
| Franka4、Piper1、Piper2 | 同目录的 `unseen_mustard_real.mp4`、`piper_pink_real.mp4`、`piper_orange_real.mp4` | 原片哈希 3/3 一致，Piper 使用原版输入 |
| Panda | `$P/workspace/agentic_real2sim/assets/robot/franka_emika_panda/` | `panda.xml`、`assets/` 下 67 个网格、LICENSE、README.md，共 70 份 |
| Piper | `$P/workspace/assets/robots/agilex_piper/piper.xml` | 1 份。两类合计 71/71 与 `robots/workspace.sha256` 一致 |
| SAM3 | `$H/models/sam3/sam3.pt`、`$H/ta_npu/sam3_src/` | 18461 就绪，1 个工作进程 |
| SAM3 接口 | `$H/ab_toolbox_1207/tree_large_eval_ds/steward/npu/src/steward_npu/` | 部署引用的 5 个 Python 文件均与上游 `steward/npu/src/steward_npu/` 一致 |
| 深度与分类 | `$P/models/depth-anything-v2-metric-indoor/`、`$P/models/siglip-so400m-patch14-384/` | 配置和 `model.safetensors` 可读 |
| Hunyuan3D 形状模型 | `$P/models/hunyuan3d-2.1/hunyuan3d-dit-v2-1/` | `config.yaml`、`model.fp16.ckpt` 可读，独立 VAE 位于同级 `hunyuan3d-vae-v2-1/` |
| Hunyuan3D 代码 | `$P/repos/Hunyuan3D-2.1/hy3dshape/hy3dshape/` | 已核对 `pipelines.py` 等 3 个文件。设置 `HUNYUAN3D_ROOT` 时填 `$P/repos/Hunyuan3D-2.1` |
| DSH 运行时 | `/var/opt/stw_agent_rt/stw_agent_rt_34d883c1d1` | 入口用该目录下的 Node 和 DSH 模块。插件自带于本补丁。 |
| Python 环境 | `$H/miniconda3/envs/ta_sam3/bin/python` | Python 3.11，依赖版本与权重 SHA-256 见 `services/deployment.json` |

**保留现有 7450 服务。** 健康检查返回 HTTP 200，深度、分类、Hunyuan3D 三项均已加载。旧入口指向的 `/data/real2scene_npu13/models` 和 `/data/real2scene_npu13/repos` 当前不可见，因此三项 `models_present` 均为假。可见资源在上表的 `$P/models` 和 `$P/repos`。本次复查了模型配置哈希及大权重大小，沿用此前逐字节计算的权重哈希，未重跑模型推理。

原片与 15 个模型文件权限为 `0644`，71 个机器人文件为 `0664`，沿途目录对其他用户有遍历权限。按普通文件权限位可读，未以其他同学的实际账号验证。挂载范围及访问控制仍可能不同。可在自己的终端执行以下只读检查。

```bash
(cd "$P/cleanroom/videos" && sha256sum --check --quiet "$S/videos.sha256")
python3 -B "$S/robots/prepare.py" --check --hash-only --workspace "$P/workspace"
python3 -B "$S/services/preflight.py" assets --with-vae
python3 -B "$S/services/preflight.py" existing
```
