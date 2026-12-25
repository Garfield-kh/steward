# 在 Steward 运行 RoboDojo

[English](README.md) | 中文

这个适配器在独立目录注册 `bench:robodojo`，不改变 PR96 的任务划分和计分。

| 后端 | 支持范围 | 结果含义 |
|---|---|---|
| `cpu`（默认） | 42 个仿真任务和 12 个 `_random` 变体 | 用 MuJoCo 计算物理和 CPU 射线交点，读取双臂 X5 网格及官方布局。控制器、碰撞体、光照和表面材质是近似实现，用颜色区分纹理块。 |
| `isaac`（实验性） | 上游安装中带双臂 X5 布局的任务 | 调用原生任务动作和奖励函数，需要已安装的 Isaac Sim 与 RTX 硬件。尚未在该硬件上实测。 |

## 启动 CPU 场景

在已装好 Steward Python 依赖的环境中，进入 `steward/` 执行以下命令。共享目录只存放资产，每台机器单独注册本地清单。

```sh
python -m pip install mujoco==4.0.1 numpy scipy Pillow
python benchmarks/robot_ports/robodojo/install.py --root ./dojo-local --assets /path/to/Assets
python -m steward.cli --root ./dojo-runs up --scenario bench:robodojo --bench-root ./dojo-local --bench-mode smoke
python -m steward.cli --root ./dojo-runs up --scenario bench:robodojo --bench-root ./dojo-local --bench-mode serve --bench-set task=push_T_random --bench-set seed=0 --bench-set layout=0
```

使用[固定版本的官方资产](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/Assets)。CPU 需要 `Assets` 里的 `Robots/x5/meshes/*.STL` 和所选的 `Eval_Layout/RoboDojo/arx_x5/<seed>/<task>_<layout>.json`。除 `stack_blocks` 和 `stack_blocks_by_language` 外，还需挂载对应物体及干扰物的 `Object/RoboDojo/<kind>/<category>/<index>/metadata.json`。清单记录绝对路径，默认使用执行注册的 Python，可用 `--python` 另选解释器。移动代码或切换环境时，请换一个本地清单目录。

`smoke` 检查三路 RGB-D、空等步数、任务指令和左肩实际运动。`serve` 打印端口地址。`ego` 和 `agent` 模式默认使用 Universal Lite，并保留在线 Python 沙箱、分割和三插件的动作门控。正式使用前请配置隔离镜像与分割服务。在 Windows 上调用 SAM 同样需要配置分割服务。`agent` 还需配置机器人智能体。

查看 V0 的 CPU 实验报告与复测步骤（[英文](REPORT.md) | [中文](REPORT.zh.md)）和 [10 局数据](results.csv)。

## 动作与结果

固定坐标系的 +X 向右，+Y 向前，+Z 向上。每个路点对应一次 25 Hz 动作，双臂各有六个关节目标（弧度）和一个归一化夹爪开度。未指定的目标保持不变。路点支持 `tcp_left`、`tcp_right`、`gripper_left`、`gripper_right` 和关节映射。以下 HTTP 命令移动左肩并闭合右夹爪。

```json
{"joints":{"L_joint1":0.15},"gripper":{"R":"close"}}
```

请读取实际编码器和 `openingM` 确认执行效果，不能仅凭闭合指令推断抓取成功。RGB-D 使用 OpenCV 相机轴，深度为沿光轴的毫米距离，0 表示未命中。观察和等待均不消耗动作步。仿真动作结果不确定时，本局作废并拒绝继续执行。

每次运行的日志保存在 `batches/benchmarks` 下的独立目录。`smoke.json` 表示接口测试结果。CPU 任务是否完成只看 `eval.json` 的 `development_success`，`success` 固定为假。统计正式成功率时应排除所有 CPU 局。原生模式读取终局仿真奖励，在默认 RGB 之外额外请求深度。本适配器不含视频评分、排行榜提交或 NPU 渲染。

## CPU 覆盖范围

运行 `python benchmarks/robot_ports/robodojo/dojo_tasks.py` 查看 54 个区分大小写的配置名及动作步数上限。通过 `--bench-set task=...`、`--bench-set seed=...` 和 `--bench-set layout=...` 选择已有布局。随机变体会加载存档中的场景和干扰物。此处不含真机任务。

两个原始堆叠场景沿用 V0 的几何和判定。其余 52 个配置使用存档位姿、元数据包围盒、组合碰撞体和分任务开发判定。简化形状和颜色代替 USD 网格和纹理，颜色提示可能降低识别难度。数字块、按钮、插杆、插槽、托盘、铰链和传送带支持交互。拧螺母检查套入后的旋转，不模拟螺纹。液体用小球近似，衣物用铰接面板近似。模仿排序、麻将和井字棋通过脚本移动物体来模拟辅助臂，图片提示使用目标缩小模型。这些差异会影响难度和完成判定。

资产测试对每个配置选一个布局，推进 25 个动作，检查编码器位移并读取三路 RGB-D。测试仅验证启动和动作链路，不能据此推算策略成功率或确认每个任务都能完成。上文 V0 报告只覆盖原始两个堆叠任务。

## 原生环境和验证

按 [RoboDojo 上游说明](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/d419d611ff7c5541be986c43e63420fa70e792c8) 安装子模块、Isaac 依赖及完整资产，确保上游仓库的 `Assets` 指向同一份数据。注册时使用 `--root ./dojo-isaac --source /path/to/RoboDojo --python /path/to/isaac/python`。运行时指定 `--bench-root ./dojo-isaac --bench-set backend=isaac`。每次启动一个环境，由 Steward 本地提供动作。布局不存在或场景不稳定时中止。

设置 `ROBODOJO_ASSETS` 和 `ROBODOJO_SOURCE` 指向资产目录与上游仓库，安装 PyYAML 和 OmegaConf，运行 `python -m pytest benchmarks/robot_ports/robodojo`。上游模型发生变化时，核对变更后用 `python benchmarks/robot_ports/robodojo/generate.py /path/to/RoboDojo /path/to/Assets` 重新生成机身描述。
