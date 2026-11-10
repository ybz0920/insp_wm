# 数据、重训练与导出

## 全量数据压缩包

`data_archives/` 包含 V8 `data_whole_v4` 引用的所有文件及 V1–V4 清单。压缩包 **172,624,776 字节（约 164.6 MiB）**，拆为四卷，每卷最多 45 MiB，满足 GitHub 普通仓库单文件限制。克隆即可取得，不依赖 Git LFS 或私有下载地址。

```bash
python scripts/restore_dataset.py
python scripts/restore_dataset.py --verify-only
```

脚本检查分卷、合并压缩包及所有解压文件 SHA-256，拒绝覆盖不一致的现有文件。合并后标准包位于 `data_archives/v8_training_data.tar.gz`，可单独保存；解压文件不重复加入 Git。

| 划分 | 片段数 | 观测时刻数 |
|---|---:|---:|
| 训练 | 496 | 155,779 |
| 验证 | 8 | 11,409 |
| 测试 | 8 | 11,417 |

496 是完整／恢复片段总数，不是完整巡检次数。基础采集尝试 128 条，历史失败及原因保留在清单中。恢复只来自训练父种子，验证／测试清单不变。seed 40048 被反复用于开发，不能作为独立最终测试。

`.npz` 含历史收到的深度、拍摄位姿、遥测、任务、观察终点、合格／稳定／完成／视线标签和已知几何。未来标签独立于输入，加载见 `dataset.py` 和 `dataset_whole.py`。

## V8 训练配方

```bash
bash scripts/train_v8.sh my_v8_retrain
```

- 8×RTX 5090，BF16，全局 batch 512，2000 次更新，学习率 1e-4。
- V7 初始化，`feedback_version=7`，启用目标边界保持和阶段均衡。
- 新 AdamW + warmup/cosine，不是精确断点恢复。
- 已提供 SOS／V7 无优化器初始化权重，原张量未变，来源哈希见 `checkpoints/bootstrap/provenance.json`。
- 原发布模型选中第 1500 步；本轮耗时 779.473 s，条件验证 ADE 0.015493497 m。

不承诺重训练逐位复现原权重；原训练仅保存 rank-zero RNG。ADE 是给定当前目标的离线误差，不能替代闭环任务和安全验证。

```bash
python evaluate_whole.py --checkpoint training/my_v8_retrain/best.pt --name my_retrain_eval --seed 40048 --video
python audit_neural_safety.py --name my_retrain_eval
python audit_kinematics.py --name my_retrain_eval
python audit_mission_finish.py --name my_retrain_eval
python scripts/check_run.py my_retrain_eval
python export_whole.py --run my_v8_retrain
python exports/my_v8_retrain/load_planner.py
```

导出采用训练时冻结源码。`checkpoints/v8/` 保留原始字节和哈希；根目录只整理环境路径，没有更改 V8 轨迹计算或任务判据。

## 数据重新采集

```bash
# 在独立实验副本运行，勿与固定数据混用
bash collect_whole_8.sh
python dataset_whole.py
```

恢复采集与冻结代码 `collect_interventions.py`、`collect_policy_recovery.py`、`freeze_whole_v2.py` 至 `freeze_whole_v4.py` 均保留。这些历史轮次依赖对应 V1/V4/V5 权重，不构成可一键重跑的完整历史流水线。复现 V8 请使用已提交实际数据和 V7 初始化，无需重跑旧轮次。
