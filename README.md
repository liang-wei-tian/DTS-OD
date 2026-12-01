# Submission Materials Overview

Last checked: 2026-12-01

## 1. Contents

This directory provides the data, labels, features, models, and reproduction code required for the results reported in the manuscript.


## 2. Directory Structure

```text

├── README.md
└── paper_submission/
    ├── 01_source_data/
    ├── 02_labels/
    ├── 03_feature_extraction/
    ├── 04_feature_engineering/
    ├── 05_main_model/
    ├── 06_cross_batch_validation/
    ├── 07_final_results/
    └── requirements.txt
```

## 3. Cohorts and Labels

### First Batch

- Number of varieties: 41.
- Number of growth and physiological traits: 25.
- Label trait selection: the between-variety coefficient of variation (CV) of the NaCl/CK ratio was used to exclude traits with CV < 0.15, leaving 19 traits. These traits were then divided by physiological function into three dimensions: membrane integrity, ion homeostasis, and growth maintenance. Three traits were retained from each dimension, giving nine traits in total.
- Class quotas: 12 salt-sensitive, 16 moderately tolerant, and 13 highly tolerant varieties.
- Columns in the growth and physiological data tables ending in `_mean` represent the mean of three replicates.
- Dimension weights: membrane integrity 30.4%, ion homeostasis 27.7%, and growth maintenance 42.0%.

### Second Batch

- Number of accessions: 68.
- For each accession, the salt damage grade of 20 individual plants was recorded on a scale from 1 to 5.
- The DI for each accession was calculated as:

```text
DI = (1*n1 + 2*n2 + 3*n3 + 4*n4 + 5*n5) / (5*20) * 100
```

- The DI values of the 68 accessions ranged from 28 to 91.
- The accessions were divided in descending order of DI into 24 salt-sensitive, 22 moderately tolerant, and 22 salt-tolerant accessions.
- Each of the 68 DI values can be calculated from the corresponding grades of 20 individual plants.

Related files:

- `paper_submission/02_labels/第二批68品种_单株耐盐等级.csv`
- `paper_submission/02_labels/第二批68品种_DI值.csv`
- `paper_submission/02_labels/第二批68品种_模型标签.csv`

`第二批68品种_单株耐盐等级.csv` uses individual plants as rows and accessions as columns. The first column is `plant_id` (P1–P20), and the remaining 68 columns are `b1–b68`.

Other label files retained in `02_labels/`:

- First-batch labels for each accession: `第一批41品种D值与耐盐等级.csv`
- Complete first-batch label report: `品种耐盐标签报告.csv`
- First-batch accession IDs: `varieties.npy`
- First-batch class array: `labels_41.npy`
- Trait weights and dimension weights: `指标权重.csv`, `维度权重.csv`
- Class distribution: `标签分布.csv`
- Traits, weights, and D-score boundaries: `label_indicators.json`

## 4. Features and Models

- Raw image features: 456D, comprising 380D texture features and 76D spectral image features.
- Fixed transformation: texture PCA to 32D, spectral image PCA to 16D, texture-spectral orthogonal decoupling, MI selection, and second-order interactions, with 20D retained in the final representation.
- The fixed 20D transformation was fitted only on the 41 first-batch varieties.
- The fixed transformation was applied directly to the second batch without refitting PCA, orthogonal decoupling, or MI.
- Fixed split for the second batch: 54 accessions for training and 14 for independent testing.
- Nested LOVO: each outer fold used 53 training accessions, and each inner fold used 52 training accessions. The healthy texture baseline was recalculated within every fold.
- Final independent test: the healthy texture baseline was constructed using the 54 training CK accessions. The CK data from the 14 test accessions were not used in the baseline.
- All model evaluations used varieties or accessions as independent units. Image-level cross-validation was not used.

Distinction between the feature files:

- `04_feature_engineering/data/features_all.npy`: standardized 456D development-set feature cache for the first batch, used for classifier comparisons. Its numerical scale differs from the raw 456D features in `Raw456D_Fixed20D_特征导出_41plus68.xlsx`.
- `04_feature_engineering/data/X_final_20d.npy`: final fixed 20D features for the first batch. Together with `第一批41品种D值与耐盐等级.csv`, this file can reproduce the first-batch LOVO result of 37/41.
- `07_final_results/batch1_41/fixed20d_transform_parameters_and_indices.npz`: complete parameters of the fixed transformation, including standardization parameters, PCA loadings, orthogonal projection, MI indices, and polynomial powers.
- Applying this NPZ file to the 456D raw features of a target batch reproduces the fixed 20D transformation. Re-extraction from the original HIPS images requires the external raw image data.
- The PCA and orthogonal projection arrays stored separately at the top level are intermediate arrays used for checks during development. They are not substitutes for the final fixed transformation parameters.

Main results:

- First batch: 37/41, Accuracy 90.24%, macro-F1 0.906.
- The first-batch result of 37/41 is a development-set result obtained by constructing and fixing the feature representation on all 41 varieties and then performing LOVO on the classifier. It is not a nested result in which PCA, orthogonal projection, or MI was refitted in each fold.
- Second-batch nested LOVO: 49/54, Accuracy 90.74%, macro-F1 0.907.
- Second-batch independent test: 13/14, Accuracy 92.86%, macro-F1 0.926.
- Overall AUC for nested LOVO: 0.987.
- The only independent-test error was a moderately tolerant accession classified as salt-tolerant, which is an adjacent-class error.
- The result of 52/54 (96.3%) under the fixed configuration and complete baseline conditions is a descriptive baseline comparison, not a nested LOVO result.

## 5. Second-Batch Result Files

`paper_submission/07_final_results/batch2_68/`

- `split_manifest_54_14.csv`: fixed 54/14 split and class labels.
- `nested_lovo/`:
  - 54 outer models
  - parameters for each outer fold
  - 54 outer-fold predictions
  - nested LOVO metrics
  - 20D features for each outer fold, with 2,916 rows in total
- `independent_test/`:
  - one final model
  - model parameters
  - 14 test predictions
  - independent-test metrics
  - 20D features under the training baseline using all 68 accessions
- `baselines/`:
  - independent-test baseline using CK data from the 54 training accessions
  - 54 outer-fold CK baselines for nested LOVO
  - CK baseline for the 41 first-batch accessions
  - combined baseline for the 95 uncorrected accessions
  - combined position-scale corrected baseline for the 95 accessions
  - baseline comparisons and sensitivity results

Baseline definitions:

- In nested LOVO, each outer fold reconstructed the baseline using the remaining 53 training CK accessions. During inner hyperparameter tuning, the baseline was further reconstructed using 52 CK accessions. `nested_lovo_outer_ck_baselines.csv` contains the 54 outer-fold baselines, while the inner baselines are reconstructed at runtime by `run_final_41plus68_rf.py`.
- The independent test used the baseline constructed from all 54 training CK accessions and did not use the 14 test CK accessions. This baseline was not a nested training baseline.
- The first-batch CK baseline, the combined baseline for 95 accessions, and the baseline-size sensitivity analysis were used for source comparisons under a fixed RF configuration. They are not nested LOVO results.

## 6. Image Feature Extraction

Processing steps in `03_feature_extraction/extract_supplement_strict_features.py`:

- Otsu thresholding was applied to nonzero pixels in the 970 nm near-infrared channel to construct the leaf mask.
- The same leaf ROI was used for all 19 bands.
- The image and mask were cropped to the same minimum bounding rectangle.
- Images were resized to 128×128 using anti-aliased interpolation, and masks were resized using nearest-neighbor interpolation.
- Each band was required to contain at least 100 valid leaf pixels.
- GLCM calculations used only pixel pairs within the leaf mask.
- Image statistics and GLCM calculations did not use background pixels.

Per-image spectral image features were saved as:

- `41品种_spectral_image_features_per_image.pkl`
- `68品种_spectral_image_features_per_image.pkl`

The corresponding field name is `spectral_image_features`.

## 7. Reproduction

Run the following command in `paper_submission/`:

```bash
python3 06_cross_batch_validation/run_final_41plus68_rf.py
```

The script writes outputs to:

```text
07_final_results/batch2_68/nested_lovo/
07_final_results/batch2_68/independent_test/
07_final_results/batch2_68/baselines/
```

To reproduce the first-batch result:

```bash
python3 05_main_model/reproduce_fixed20d_lovo.py
```

The expected result is 37/41, Accuracy 90.2439%, and macro-F1 0.906292.

## 8. File Verification

- First-batch IDs: `v1–v41`.
- Second-batch IDs: `b1–b68`.
