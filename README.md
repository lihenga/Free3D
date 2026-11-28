# Free3D：论文代码复现

依据论文 `Free3D_VisualComputer.tex` 和 `network.pdf` 重建。这里是**重新实现的代码**，不是找回的历史源码或权重。本次没有修改论文，也没有重跑论文数据和实验矩阵。

已实现 SAM + MoGe-2 伪标签构建、稀疏 IR 编码器、FAC `256+256+32 → 544 → 256`、动态点击、BCE+Dice、训练/推理/评估、IR/FAC 消融开关与八 seed 统计。网络五级通道按论文图为 `32/64/128/256/512`。

实现依据和未披露细节的选择见 [docs/reproduction.md](docs/reproduction.md)。功能验证记录和原始日志保留在本地，不随代码上传。原 Easy3D 说明保存在 [docs/README.easy3d.md](docs/README.easy3d.md)，原 Easy3D 模型和脚本保留。

## 安装

Python >=3.10。先按设备安装 PyTorch >=2.2，再执行：

```bash
pip install -e .
```

默认 `model.backend: torch` 是使用稀疏坐标索引的正确性参考实现，不构建完整稠密场景，支持 CPU/CUDA/HIP；**不用于复现 A100 延迟**。NVIDIA 上可安装匹配的 `spconv-cu121`，设置 `model.backend: spconv` 加速全通道卷积；真正的 depthwise 卷积仍走参考路径。可选 spconv 路径本次未运行。

离线教师额外需要官方 [SAM](https://github.com/facebookresearch/segment-anything)、[MoGe](https://github.com/microsoft/MoGe) 和论文指定权重。训练入口不自动下载：

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
pip install git+https://github.com/microsoft/MoGe.git
```

## 数据接口

JSONL manifest 每行一个输入帧/场景，明确列出对象。相对 `sample` 路径以 manifest 所在目录解析：

```json
{"scene_id":"scene0000_00","cluster_id":"scene0000_00","sample":"samples/frame_00000000.npz","object_ids":[0,1]}
```

NPZ：`points [P,3]` 米制、`colors [P,3]` uint8 或 `[0,1]`、`masks [M,P]` 二值、`object_ids [M]`；可提供 `valid [P]`。背景点必须保留，多个掩码可重叠。也支持带 `label` 的 AGILE3D PLY 或 NPZ 的 `instance_ids [P]`；无效标签 `-1` 不参与损失和指标。

已有 AGILE3D split 可转换为 manifest；`--check` 在任何模型运行前验证输入支撑并输出排除清单：

```bash
python scripts/prepare_manifest.py --data-root /data/agile3d/ScanNet --split val --output data/benchmarks/scannet40.jsonl --check
```

KITTI-360 按 sequence 聚类时，使用 `--clusters scene_to_sequence.json` 显式提供分组；S3DIS 按 room，ScanNet/ScanNet++ 按 scene。适配器不包含数据下载或未公开的历史对象清单。

生成伪标签的 frame JSONL 包含 `scene_id`、数字 `frame_id`、`rgb`、`pose`、`intrinsics` 文件路径。pose 为 OpenCV camera-to-scene 4×4矩阵；可提供 `bounds: [[xmin,ymin,zmin],[xmax,ymax,zmax]]`。矩阵支持 TXT/NPY：

```bash
python scripts/build_pseudo.py configs/free3d.yaml --frames data/frames.jsonl --output data/pseudo --device cuda
```

先验证有效帧，再按 scene 内数字顺序 stride-100 采样。`--cached` 从记录的 `teacher_npz` 读取 `points [H,W,3]`、`masks [M,H,W]` 和可选 `valid [H,W]`；`--already-sampled` 防止二次采样。输出目录必须不存在，防止覆盖数据。输入清单只应包含官方训练 scenes。**本次没有运行真实教师或生成论文数据。**

## 训练与消融

修改 `configs/free3d.yaml` 的 manifest 路径。正式配置为四卡、每卡一个输入/四 queries、1024 epochs、5 cm voxels、fp16、AdamW `lr=1e-4, weight_decay=0.05`、PolyLR `power=0.9`：

```bash
torchrun --standalone --nproc_per_node=4 scripts/train_free3d.py configs/free3d.yaml --work-dir experiments/free3d/seed17 --seed 17
```

八个 seed：`17 29 43 71 101 131 173 211`。命令只启动指定的一个 seed，不自动跑矩阵。最终权重名为 `epoch_1024_final.pth`，附 SHA256、实际配置与优化器/调度器/随机状态。用 `--resume experiments/free3d/seed17/epoch_0010.pth` 恢复。

组件消融用 `--ir 0/1 --fac 0/1`；off/off 是 Free3D 内部控制，不代表完整 Easy3D。原基线仍用 `scripts/train.py configs/default.yaml --exp_dir ...`。CPU 调试用 `python scripts/train_free3d.py ... --device cpu`，应另存小配置。

## 评估与用户推理

```bash
python scripts/evaluate_free3d.py configs/free3d.yaml --checkpoint experiments/free3d/seed17/epoch_1024_final.pth --manifest data/benchmarks/scannet40.jsonl --output experiments/free3d/seed17/scannet40.jsonl --device cuda
python scripts/summarize_free3d.py experiments/free3d/seed*/scannet40.jsonl --output experiments/free3d/scannet40.summary.json
```

汇总命令使用 shell 通配符；PowerShell 下请显式列出文件。评估读取 checkpoint seed，遍历 manifest 全部对象，每对象等权；IoU 单位 `[0,1]`。汇总要求各 seed 的对象和 cluster 一致，输出 ddof=1 SD 和 10,000 次 cluster bootstrap；`--compare` 可传对应参考运行，计算 seed 配对 t 区间。`--policy boundary/random` 提供点击策略接口，定义见复现说明。

用户推理只读点云和点击，无需 GT：

```bash
python scripts/infer_free3d.py configs/free3d.yaml --checkpoint /path/to/checkpoint.pth --input /path/to/points_rgb.npz --clicks /path/to/clicks.json --output prediction.npz --device cuda
```

点击 JSON：`{"coords":[[[1.2,0.4,0.8],[1.3,0.4,0.8]]],"labels":[[1,0]]}`。坐标为米、与输入点云同坐标系；1=正、0=负、2=无效。可调用 `encode()` 缓存场景，再调用 `predict()` 更新点击。

## 本次验证

在独立 CPU 容器中使用合成数据完成10项功能检查。安装后可在仓库根目录复查：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -v
```

没有生成声称达到论文指标的权重。默认复现参数量与历史模型的差异仅记录为尚未恢复的实现细节，不作为论文数值错误的证据。

## 许可

保留原 Easy3D/Meta 代码及 LICENSE，沿用现有非商业许可证约束。SAM、MoGe-2 和数据集各遵守自身许可；使用时应同时引用 Free3D、Easy3D、SAM、MoGe-2。
