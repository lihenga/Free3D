# Free3D 实现依据与边界

## 依据

以论文 `Free3D_VisualComputer.tex` 和 `network.pdf` 为正式方法依据。作者已明确：FAC 为 `256/256/32 → 544 → 256`，IR 必须进入实际前向，稿件红色数值已经核验、仅标记未更新。本次不修改论文，不反向用复现差异判断论文数值错误。

已有 Easy3D 代码仅用于基础接口、two-way transformer 和继承的融合路径；不是原始 Free3D 实现。邻近 `easy3d-main` 也不是论文原实现，本次没有据其反推论文结论。没有原历史 config/checkpoint 的细节记录为实现选择，不编造历史运行记录。

## 方法对照

| 论文内容 | 代码 | 实现 |
|---|---|---|
| 像素对齐 lifting | `free3d/pseudo.py` | 相同有效像素选择坐标和标签，保留背景 |
| SAM ViT-H / MoGe-2 参数 | `configs/free3d.yaml`，`scripts/build_pseudo.py` | SAM automatic generator；MoGe v2 resolution9/fp16/mask/force-projection |
| 有效帧过滤后 stride100 | `scripts/build_pseudo.py` | 每 scene 数字排序；先验 RGB/pose/intrinsics 再采样 |
| proposal/export/reference audit 分离 | 同上 | exporter 无参考 mask 输入，逐 attempt 记录互斥拒收原因 |
| 稀疏五级 U-Net | `free3d/encoder.py` | 图示 `32,64,128,256,512`，稀疏 stride2/inverse conv |
| 7³ depthwise IR | `InvertedResidual`，`free3d/sparse.py` | 独立逐通道空间权重；LN/expand/GELU/project/Layer Scale/残差 |
| FAC | `free3d/model.py:decode` | PE256、type256、feature32拼接，Linear544→256 |
| decoder / implicit fusion | `easy3d/model/decoder.py`，`free3d/model.py` | 继承 two-way transformer；两输出 token 点积之差 |
| 无效点击 / 点映射 | `decode/predict/forward`，`free3d/data.py` | 屏蔽无效 token 的 attention key；已完成查询保持预测；inverse voxel index 回映射 |
| largest-error 点击 | `free3d/clicks.py` | 对照已有 helper 的 FP/FN 各自最远内点规则，分块计算距离 |
| BCE+Dice across clicks | `free3d/model.py:forward` | 逐步 valid voxels BCE+Dice，再按点击数平均 |
| 配置与组件消融 | `scripts/train_free3d.py` | 1024 epochs、4 queries、AdamW/PolyLR/fp16、八 seeds、IR/FAC 开关 |
| 对象全量评估 | `free3d/evaluation.py` | 按显式对象清单遍历；query chunk 不改变评估总体 |
| mean/SD/CI | `scripts/summarize_free3d.py` | object macro、ddof1 seed SD、cluster bootstrap、paired seed t 区间 |
| 在线用户推理 | `encode/decode/predict`，`scripts/infer_free3d.py` | 只需 XYZ/RGB 与点击，教师与 GT 不进入在线路径 |

## 未唯一规定的实现细节

下列是公开的重建默认值，不能当成恢复出的历史配置：

- 每级2块、扩展倍率4、Layer Scale 初值 `1e-6`。通道来自图，图未唯一规定倍率或重复次数。
- skip 拼接后线性投影、输出 LayerNorm/ReLU；down/up 为 kernel2 学习型稀疏卷积及占用映射一致的 inverse conv。图未给出全部 skip、transition 与归一化细节。
- 输入为归一化 XYZ+RGB。voxel 颜色取均值，掩码取输入顺序中最后一个有效点，将已有覆盖规则确定化；体素边界标签冲突的处理仍需历史配置才能逐项对齐。
- harmonic PE 采用已有接口的 `2**[0..11]` 正弦/余弦，72→256；type 表含正、负、无效三项。FAC 严格使用32维采样特征，不额外扩成256。
- 点击不替换成“最大连通分量中心”：已有 helper 对 FP/FN 分别计算到各自补集的最近距离再取最大。FP/FN 同分保留 FP，组内同分保留最小 voxel index。无有效误差或无补集支撑时返回 invalid。
- boundary 接口选择距误差补集最近的 error voxel；random 在 FP∪FN 均匀采样。论文没有唯一规定 boundary-biased 的概率核，因此不能声称恢复了历史策略的确切采样器。
- 无参考导出优先级：技术失败 → 无 PointMap 支撑 → 坐标/lifting 不合法 → 体素不足 → 边界截断/占比>0.60 → 碎片。0.60来自论文；min foreground voxels=1、边界为四边接触、碎片为26邻域多连通分量，是可配置的重建选择。支持6邻域；不会为凑历史计数调整过滤器。
- pose 使用提供的 camera-to-scene，不对参考几何拟合 registration/scale。scene bounds 从 frame manifest 读取，不凭空构造历史边界。
- PyTorch 参考后端只在 occupied sites 计算。spconv 不支持 `groups>1`，因此不把普通卷积冒充 depthwise；可选 spconv 仅加速全通道 SubMConv，depthwise 仍用真实参考实现。

默认重建实例实测 **14,043,392** 参数；论文历史正式模型为 **13,886,720**，相差156,672。block 重复、skip/transition、bias/normalization 等完整细节尚未逐参数恢复。没有用无作用参数凑数，也没有改论文；当前是符合披露方法的可运行重建，不能称为历史 checkpoint 的逐参数恢复。

## 范围与验证含义

本次不运行真实数据生成、1024 epoch训练、八seed矩阵、四数据集评估、人工试验或A100计时。没有重造159,605个历史样本、原manifest、历史权重或日志。合成流程验证不等于论文指标复现。

source/mask/oracle 对照可通过同格式的点云/masks manifest 替换；已提供 IR/FAC 和点击策略接口。辅助 temporal association、pose-aware track fusion、人类试验UI、参考标签质量审计不属于本次核心路径重建，不能在缺少历史算法细节和输入清单时声称已经恢复。这些附加分析不进入独立帧主方法。

原 Easy3D 路径保留，共享 decoder 仅增加向后兼容的可选 padding mask。训练输出保存实际 cfg/seed、manifest hash、revision/dirty 状态、optimizer/scheduler 和 epoch 边界 Torch RNG。临时合成权重不会作为论文模型交付。

## 来源

- 本地正式 TeX 与 `network.pdf`，读取快照 hash 和验证记录保留本地。
- 本仓库初始 `b3f5bd7`，前一提交 `ecf80f9`。
- [SAM 官方 generator](https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/automatic_mask_generator.py)。
- [MoGe-2 官方 infer](https://github.com/microsoft/MoGe/blob/main/moge/model/v2.py)。
- [spconv 官方 conv](https://github.com/traveller59/spconv/blob/master/spconv/pytorch/conv.py)，当前显式限制 `groups == 1`。
