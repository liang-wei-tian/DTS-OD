# 提交材料总说明

最后核对：2026-12-01

## 1. 内容

本目录用于提供论文结果所需的数据、标签、特征、模型和复现代码。

文件大小和校验值见 `paper_submission/FILE_MANIFEST.csv`。

## 2. 目录结构

```text
论文最终材料汇总_20261020/
├── README.md
└── paper_submission/
    ├── 01_source_data/
    ├── 02_labels/
    ├── 03_feature_extraction/
    ├── 04_feature_engineering/
    ├── 05_main_model/
    ├── 06_cross_batch_validation/
    ├── 07_final_results/
    ├── requirements.txt
    └── FILE_MANIFEST.csv
```

## 3. 队列与标签

### 第一批

- 品种数：41。
- 生长生理指标：25 项。
- 标签指标筛选：按 NaCl/CK 比值的品种间 CV，剔除 CV<0.15 的指标后保留 19 项；再按生理功能分为膜完整性、离子稳态和生长维持三个维度，每个维度保留 3 项，共 9 项。
- 类别配额：敏感 12、中耐 16、高耐 13。
- 生长、生理数据表列名以 `_mean` 结尾，表示三次重复的平均值。
维度占比：膜完整性 30.4%，离子稳态 27.7%，生长维持 42.0%。

### 第二批

- 材料数：68。
- 每个品种记录 20 个单株的盐害等级，等级为 1–5。
- 每个品种的 DI：

```text
DI = (1*n1 + 2*n2 + 3*n3 + 4*n4 + 5*n5) / (5*20) * 100
```

- 68 个品种的 DI 范围为 28–91。
- 按 DI 从高到低划分：敏感 24、中耐 22、耐盐 22。
- 68 个 DI 均可由对应的 20 个单株等级计算得到。

相关文件：

- `paper_submission/02_labels/第二批68品种_单株耐盐等级.csv`
- `paper_submission/02_labels/第二批68品种_DI值.csv`
- `paper_submission/02_labels/第二批68品种_模型标签.csv`

`第二批68品种_单株耐盐等级.csv` 采用单株为行、品种为列：第一列为
`plant_id`（P1–P20），其余 68 列为 `b1–b68`。

`02_labels/` 保留的其他标签文件：

- 第一批逐材料标签：`第一批41品种D值与耐盐等级.csv`
- 第一批完整标签报告：`品种耐盐标签报告.csv`
- 第一批材料编号：`varieties.npy`
- 第一批类别数组：`labels_41.npy`
- 指标权重与维度权重：`指标权重.csv`、`维度权重.csv`
- 类别分布：`标签分布.csv`
- 指标、权重和 D 值边界：`label_indicators.json`

## 4. 特征与模型

- 原始图像特征：456D，包括 380D 纹理特征和 76D 光谱图像特征。
- 固定变换：纹理 PCA 32D、光谱图像 PCA 16D、纹理–光谱正交解耦、MI 筛选、二阶交互，最终保留 20D。
- 固定 20D 变换只在第一批 41 个品种上拟合。
- 第二批直接应用该固定变换，不重新拟合 PCA、正交解耦或 MI。
- 第二批固定划分：54 份训练、14 份独立测试。
- 嵌套 LOVO：每个外层折使用 53 份训练，内层使用 52 份训练；健康纹理基线在每一折重新计算。
- 最终独立测试：使用 54 份训练 CK 构建健康纹理基线，14 份测试 CK 不参与基线。
- 所有模型评价均以品种/材料为独立单位，不使用图像级交叉验证。

特征文件的用途区分：

- `04_feature_engineering/data/features_all.npy`：第一批已标准化的 456D
  开发集特征缓存，用于分类器比较；其数值尺度与
  `Raw456D_Fixed20D_特征导出_41plus68.xlsx` 中的原始 456D 特征不同。
- `04_feature_engineering/data/X_final_20d.npy`：第一批最终固定 20D 特征，
  与 `第一批41品种D值与耐盐等级.csv` 配合可复现 37/41 的第一批 LOVO 结果。
- `07_final_results/batch1_41/fixed20d_transform_parameters_and_indices.npz`：
  固定变换的完整参数，包括标准化参数、PCA 载荷、正交投影、MI 索引和
  多项式幂次。
- 将上述 NPZ 应用于目标批次的 456D 原始特征即可复现固定 20D 变换；
  若要从原始 HIPS 图像重新提取，则还需要外部原始图像。
- 顶部单独保存的 PCA 和正交投影数组是开发阶段的中间核对数组，不作为
  最终固定变换参数的替代文件。

主要结果：

- 第一批：37/41，Accuracy 90.24%，macro-F1 0.906。
- 第一批 37/41 是在全部 41 个品种上构建并固定特征表示后，对分类器执行
  LOVO 得到的开发集结果；它不是逐折重新拟合 PCA、正交投影或 MI 的嵌套结果。
- 第二批嵌套 LOVO：49/54，Accuracy 90.74%，macro-F1 0.907。
- 第二批独立测试：13/14，Accuracy 92.86%，macro-F1 0.926。
- 嵌套 LOVO 总体 AUC：0.987。
- 独立测试唯一错误为中耐判为耐盐，属于相邻等级错误。
- 固定配置、完整基线条件下的 52/54（96.3%）是描述性基线比较结果，不是嵌套 LOVO 结果。

## 5. 第二批结果文件

`paper_submission/07_final_results/batch2_68/`

- `split_manifest_54_14.csv`：54/14 固定划分和类别标签。
- `nested_lovo/`：
  - 54 个外层模型
  - 每个外层折的参数
  - 54 份外层预测
  - 嵌套 LOVO 指标
  - 每种外层折对应的 20D 特征，共 2,916 行
- `independent_test/`：
  - 1 个最终模型
  - 模型参数
  - 14 份测试预测
  - 独立测试指标
  - 全部 68 份材料训练基线下的 20D 特征
- `baselines/`：
  - 独立测试 54 份训练 CK 基线
  - 54 组嵌套外层 CK 基线
  - 第一批 41 份 CK 基线
  - 95 份未校正组合基线
  - 95 份位置–尺度校正组合基线
  - 基线比较与敏感性结果

基线口径说明：

- 嵌套 LOVO 的每个外层折使用剩余 53 份训练 CK 重建基线；内层调参时进一步
  使用 52 份 CK 重建。`nested_lovo_outer_ck_baselines.csv` 保存 54 组外层
  基线，内层基线由 `run_final_41plus68_rf.py` 在运行时重建。
- 独立测试使用全部 54 份训练 CK 基线，不使用 14 份测试 CK；该基线不属于
  嵌套训练基线。
- 第一批 CK 基线、95 份组合基线和基线数量敏感性分析用于来源比较，采用
  固定 RF 配置，不是嵌套 LOVO 结果。

## 6. 图像特征提取

`03_feature_extraction/extract_supplement_strict_features.py` 的处理流程：

- 对 970 nm 近红外通道的非零像素应用 Otsu 阈值，构建叶片掩膜。
- 19 个波段使用同一个叶片 ROI。
- 图像和掩膜裁剪到同一最小外接矩形。
- 图像缩放到 128×128，使用抗锯齿插值；掩膜使用最近邻插值。
- 每个波段至少需要 100 个有效叶片像素。
- GLCM 只使用位于叶片掩膜内的像素对。
- 图像统计量和 GLCM 均不使用背景像素。

逐图光谱图像特征保存为：

- `41品种_spectral_image_features_per_image.pkl`
- `68品种_spectral_image_features_per_image.pkl`

对应的字段名为 `spectral_image_features`。

## 7. 复现

在 `paper_submission/` 下运行：

```bash
python3 06_cross_batch_validation/run_final_41plus68_rf.py
```

脚本会写入：

```text
07_final_results/batch2_68/nested_lovo/
07_final_results/batch2_68/independent_test/
07_final_results/batch2_68/baselines/
```

第一批复现：

```bash
python3 05_main_model/reproduce_fixed20d_lovo.py
```

应得到 37/41、Accuracy 90.2439%、macro-F1 0.906292。

## 8. 文件校验

- 第一批编号：`v1–v41`。
- 第二批编号：`b1–b68`。
- `paper_submission/FILE_MANIFEST.csv` 记录文件大小与 SHA-256。
