# V8 数据分卷

四个 `v8_training_data.tar.gz.partNNN` 按编号拼接为标准 tar.gz。包含训练 496、验证 8、测试 8 条完整／恢复片段，以及 V1–V4 清单。

仓库根目录执行：

```bash
python scripts/restore_dataset.py
```

脚本验证分卷、整包、解压文件的 SHA-256，拒绝覆盖内容不匹配的文件。数据来自仿真，不含用户文档或真实采集个人数据。格式见 [训练说明](../docs/TRAINING.md)，校验值见 `dataset_manifest.json`。
