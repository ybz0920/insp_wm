# 安装与复跑

原 V8 使用 Linux、Python 3.9、Habitat-Sim 0.3.3、PyTorch 2.8.0+cu128、RTX 5090。渲染使用 EGL/headless；Windows 原生不是完整仿真的验证平台。训练需要八张 GPU，单次闭环评估只需一张。

```bash
conda env create -f environment.yml
conda activate insp-wm
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch, habitat_sim, magnum, quaternion, trimesh; print(torch.__version__, torch.cuda.is_available())"
```

Habitat-Sim 自带 Magnum bindings，不要另装无关的同名 `magnum` 包。`numpy-quaternion` 通过 Conda 安装。驱动需支持 CUDA 12.8。上述是根据实际环境整理的安装配方；新机器 Conda 求解和驱动配置仍需本机验证。

迁移验证使用原服务器的已安装环境，在独立代码目录运行，见 [发布验证](RELEASE_VALIDATION.md)。这不等于从空白操作系统完成安装验证。

## 可配置入口

新入口相对仓库定位文件，不依赖原服务器绝对路径，默认使用已激活环境的 `python`。

| 环境变量 | 用途 |
|---|---|
| `INSP_PYTHON` | Python 可执行文件 |
| `INSP_PYTHON_RUNTIME` | 可选的已有 Python 环境包装脚本 |
| `INSP_SOS_CHECKPOINT` | SOS 初始化，默认 `checkpoints/bootstrap/sos_init.pt` |
| `INSP_LEGACY_DIR` | 旧编码器源码，默认仓库 `legacy/` |
| `CUDA_VISIBLE_DEVICES` | 评估选择一张 GPU；八卡训练启动器明确使用 0–7 |

```bash
INSP_PYTHON=/path/to/env/bin/python bash scripts/evaluate_v8.sh local_replay
```

独立权重加载仅需 PyTorch；仓库校验和数据恢复脚本仅需 Python 标准库。

## 常见问题

- EGL 初始化失败：检查驱动、GPU 映射和可见设备。
- 缺少 `.npz`：先运行 `python scripts/restore_dataset.py`。神经评估只需提交的划分清单，无需解压数据。
- 输出目录已存在：换运行名称，避免污染证据。
- 缺少旧服务器目录：新主线无此依赖；`archive/` 冻结历史脚本保留原环境要求。
- 中文绘图工具缺字体：已提交 PNG/SVG 成品；历史工具依赖微软雅黑，与模型运行无关。
