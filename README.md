# C919 空地联合巡检世界模型与直接轨迹规划 · V8

基于 SOS 编码器初始化的无人车／无人机联合巡检研究工程。仓库包含 **网络、训练、数据采集、Habitat-Sim 仿真、C919 参数化场景、规则基线、V8 权重、完整训练数据压缩分卷、闭环评估和演示**。

当前基线在同一固定开发案例中，两次完成全机九个代表性目标、地面绕机一周并返回。推理直接生成联合轨迹，没有轨迹库选择或 A* 接管。

![全机九点巡检及返回](evidence/v8/preview_complete.jpg)

[演示视频（约 16 倍速）](evidence/v8/demo.mp4) · [网络结构](docs/ARCHITECTURE.md) · [环境安装](docs/SETUP.md) · [训练与数据](docs/TRAINING.md) · [仿真与任务](docs/SIMULATION.md) · [结果边界](docs/RESULTS.md)

## 已验证的 V8 结果

| 项目 | 原权重／导出权重复跑 |
|---|---|
| 开发任务 | `c919_whole_perimeter_nine_v1`，seed `40048` |
| 九点巡检、绕机、返回 | 两次均完成，轨迹完全一致 |
| 用时 | 328.8 仿真秒 |
| 地面／空中净空保守下界 | 2.057512 / 2.088579 m |
| 外部安全拦停 | 地面 0，空中 0 |
| A* 搜索／接管 | 0 / 0 |
| 返回位置误差 | 地面 0.157754 m，空中 0.090391 m |
| 参数量 | 4,189,696 |
| 单张 RTX 5090 推理 | 中位数约 101 ms，P95 约 102 ms |

这是反复用于工程迭代的**一个开发案例**，两次复跑证明可复现性，不构成统计成功率或跨场景泛化证据。九点不等于全表面覆盖。此阶段没有测试集闭环结果，也未证明空中信息对地面规划的独立增益。

## 快速开始

完整仿真推荐 Linux + NVIDIA GPU；Windows 可查看结果、校验和解压数据。先按 [安装说明](docs/SETUP.md) 安装 PyTorch CUDA 12.8、Habitat-Sim 0.3.3 及依赖。

```bash
git clone https://github.com/ybz0920/insp_wm.git
cd insp_wm

# 标准库即可运行：验证模型、场景、数据分卷与历史证据
python scripts/verify_repository.py

# 只需已安装 PyTorch：独立严格加载 V8 模型
python checkpoints/v8/load_planner.py

# 完整闭环演示 + 安全、运动约束、返回审计；只使用一张 GPU
CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_v8.sh my_v8_replay

# 合并、解压、逐文件校验全部训练／验证／测试数据
python scripts/restore_dataset.py

# 八卡按 V8 配方重新训练；需显式执行
bash scripts/train_v8.sh my_v8_retrain
```

结果写入 `evaluation/<名称>/`，含视频、轨迹、报告和三个审计。已存在的评估／训练目录不会被覆盖；重复运行请更换名称。

## 代码导航

| 目录／文件 | 内容 |
|---|---|
| `model.py`, `model_whole.py`, `legacy/` | SOS 初始化编码器、融合、联合轨迹解码、巡检后果头 |
| `whole_env.py`, `scene_runtime.py`, `safety.py` | 仿真交互、渲染、碰撞、运动与安全规则 |
| `whole_aircraft_tasks.py`, `assets/` | 全机九点、安全观察终点、飞机模型和配置 |
| `build_scene.py`, `demo_robots.py`, `robot_assets/` | 参数化飞机及机器人资产生成 |
| `rule_planner.py`, `whole_aircraft_demo.py` | A*／规则基线和可视化 |
| `collect_whole.py`, `collect_policy_recovery.py` | 专家及训练集内策略恢复数据采集 |
| `dataset_whole.py`, `freeze_whole_v*.py` | 时序输入、条件未来标签、划分与冻结 |
| `train_whole.py`, `scripts/train_v8.sh` | 八卡 BF16 训练与 V8 固定配方 |
| `evaluate_whole.py`, `audit_*.py`, `export_whole.py` | 闭环评估、审计、导出 |
| `checkpoints/v8/` | V8 推理权重和训练时冻结的网络源码 |
| `checkpoints/bootstrap/` | V7 与 SOS 初始化权重，无优化器 |
| `data_archives/`, `data_whole_v*/manifest.json` | 全量数据分卷、划分、逐文件 SHA-256 |
| `evidence/`, `docs/images/` | 历史复跑、训练记录、结构图、发布验证 |
| `archive/`, `ITERATION_LOG.txt` | 原运行源码快照、历史工具、V1–V8 迭代记录 |

根目录保留早期局部任务和中间版本诊断工具；**当前主线以 `scripts/evaluate_v8.sh` 和 `scripts/train_v8.sh` 为入口**。早期脚本的 V1–V7 路径表示历史实验，不代表包含这些实验的全部输出。

## 方法和部署范围

网络融合已经收到的空地深度历史、拍摄位姿／消息年龄、遥测、任务进度、安全观察终点和已知几何，输出 `[B,24,2,3]` 连续位置轨迹，覆盖 4.8 秒，每次只执行 0.2 秒。所有网络和联合规划计算部署在无人车侧；无人机负责感知、回传与执行。

任务顺序、观察终点、相机跟踪、终点制动和安全检查仍采用规则。后果头目前用于辅助监督。它是**目标条件的联合直接轨迹规划基线**，不是完整任务调度的纯黑箱端到端系统，也不是已证明的世界模型策略优化器。

场景按中国商飞公开尺寸构建，是近似几何模型，不包含厂家 CAD、真实缺陷或飞行动力学。尺寸出处见 [assets/sources.json](assets/sources.json)。仓库未擅自添加开源许可证；第三方依赖沿用各自许可证，代码／资产的再分发授权由权利人确定。
