"""Export the frozen batch-1 fixed-20D transform parameters and indices.

The exported transform follows the fixed batch-1 feature chain used for the
final batch-2 cross-batch evaluation:
  1. fit StandardScaler on each batch-1 texture attribute block (5 x 76D);
  2. fit separate StandardScaler objects on spectral Diff (38D) and Ratio (38D);
  3. fit texture PCA (32D) and spectral PCA (16D);
  4. fit the least-squares orthogonal projection W (32 x 16);
  5. select MI top-40 orthogonal dimensions;
  6. build degree-2 interaction-only polynomial features;
  7. select MI top-20 polynomial features.

Outputs are written under results/ and do not overwrite the source data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


SEED = 42
BASE_DIR = Path(__file__).resolve().parents[1]
EXPORT_PATH = (
    BASE_DIR
    / "01_source_data"
    / "common_41plus68"
    / "Raw456D_Fixed20D_特征导出_41plus68.xlsx"
)
RESULT_DIR = BASE_DIR / "07_final_results" / "batch1_41"
NPZ_PATH = RESULT_DIR / "fixed20d_transform_parameters_and_indices.npz"
JSON_PATH = RESULT_DIR / "fixed20d_transform_parameters_and_indices.json"
PRIMARY_CSV_PATH = RESULT_DIR / "fixed20d_selected_primary40.csv"
FINAL_CSV_PATH = RESULT_DIR / "fixed20d_selected_final20.csv"


def _category(name: str) -> str:
    """判断多项式特征属于主效应还是交互项。"""
    parts = name.split("×")
    if len(parts) == 1:
        return "Main effect"
    first, second = parts
    if first.startswith("T") and second.startswith("T"):
        return "Texture x Texture"
    if first.startswith("S") and second.startswith("S"):
        return "Spectral x Spectral"
    return "Texture x Spectral"


def main() -> None:
    """从第一批原始 456D 特征重新拟合全部固定变换参数。"""
    raw = pd.read_excel(EXPORT_PATH, sheet_name="Raw456D")
    fixed = pd.read_excel(EXPORT_PATH, sheet_name="Fixed20D")
    raw["variety"] = raw["variety"].astype(str).str.upper()
    raw["batch"] = raw["batch"].astype(str).str.lower()
    fixed["variety"] = fixed["variety"].astype(str).str.upper()
    fixed["batch"] = fixed["batch"].astype(str).str.lower()

    feature_columns = [
        column
        for column in raw.columns
        if column not in ("variety", "batch", "label", "label_name")
    ]
    old = raw[raw["batch"] == "old"].copy()
    if len(old) != 41:
        raise ValueError(f"Expected 41 batch-1 varieties, got {len(old)}")

    X_old = old[feature_columns].to_numpy(dtype=np.float64)
    y_old = old["label"].astype(int).to_numpy()

    # 5 个 GLCM 属性块分别标准化。
    texture_scalers = []
    texture_blocks = []
    for attribute in range(5):
        start = attribute * 76
        stop = (attribute + 1) * 76
        scaler = StandardScaler().fit(X_old[:, start:stop])
        texture_scalers.append(scaler)
        texture_blocks.append(scaler.transform(X_old[:, start:stop]))

    # 光谱 Diff 和 Ratio 分成两个独立标准化器。
    diff_scaler = StandardScaler().fit(X_old[:, 380:418])
    ratio_scaler = StandardScaler().fit(X_old[:, 418:456])
    scaled_old = np.hstack(
        texture_blocks
        + [
            diff_scaler.transform(X_old[:, 380:418]),
            ratio_scaler.transform(X_old[:, 418:456]),
        ]
    )

    # 纹理保留 32 个主成分，光谱图像特征保留 16 个主成分。
    texture_pca = PCA(n_components=32, random_state=SEED).fit(scaled_old[:, :380])
    spectral_pca = PCA(n_components=16, random_state=SEED).fit(scaled_old[:, 380:])
    texture_scores = texture_pca.transform(scaled_old[:, :380])
    spectral_scores = spectral_pca.transform(scaled_old[:, 380:])
    # 用纹理 PCA 解释光谱 PCA，取其残差作为光谱正交补。
    projection = np.linalg.lstsq(texture_scores, spectral_scores, rcond=None)[0]
    orthogonal_old = np.hstack(
        [texture_scores, spectral_scores - texture_scores @ projection]
    )

    # 先从 48D 正交特征中选择 40D 主效应候选。
    mi_primary = mutual_info_classif(orthogonal_old, y_old, random_state=SEED)
    selected_primary = np.argsort(mi_primary)[::-1][:40].astype(np.int64)

    # 构造 40 个主效应和 780 个两项交互，共 820D 候选池。
    polynomial = PolynomialFeatures(2, interaction_only=True, include_bias=False)
    polynomial_old = polynomial.fit_transform(orthogonal_old[:, selected_primary])
    mi_final = mutual_info_classif(polynomial_old, y_old, random_state=SEED)
    selected_final = np.argsort(mi_final)[::-1][:20].astype(np.int64)

    base_names = [f"T{i + 1}" for i in range(32)] + [
        f"S{i + 1}" for i in range(16)
    ]
    primary_names = [base_names[index] for index in selected_primary]
    polynomial_names = [
        str(name).replace(" ", "×")
        for name in polynomial.get_feature_names_out(primary_names)
    ]
    final_names = [polynomial_names[index] for index in selected_final]
    final_categories = [_category(name) for name in final_names]

    # 与导出表中的 Fixed20D 做数值自检。
    transformed_old = polynomial_old[:, selected_final]
    exported_old = (
        fixed[fixed["batch"] == "old"]
        .set_index("variety")
        .loc[old["variety"], [f"Fixed20D_{i}" for i in range(20)]]
        .to_numpy(dtype=np.float64)
    )
    max_abs_difference_vs_export = float(
        np.max(np.abs(transformed_old - exported_old))
    )

    # 保存全部参数、索引和特征名称，供跨批次直接复用。
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        NPZ_PATH,
        seed=np.array(SEED, dtype=np.int64),
        raw_feature_names=np.asarray(feature_columns, dtype=str),
        texture_scaler_means=np.vstack(
            [scaler.mean_ for scaler in texture_scalers]
        ),
        texture_scaler_scales=np.vstack(
            [scaler.scale_ for scaler in texture_scalers]
        ),
        diff_scaler_mean=diff_scaler.mean_,
        diff_scaler_scale=diff_scaler.scale_,
        ratio_scaler_mean=ratio_scaler.mean_,
        ratio_scaler_scale=ratio_scaler.scale_,
        pca_texture_components=texture_pca.components_,
        pca_texture_mean=texture_pca.mean_,
        pca_texture_explained_variance_ratio=(
            texture_pca.explained_variance_ratio_
        ),
        pca_spectral_components=spectral_pca.components_,
        pca_spectral_mean=spectral_pca.mean_,
        pca_spectral_explained_variance_ratio=(
            spectral_pca.explained_variance_ratio_
        ),
        orthogonal_projection_W=projection,
        selected_primary_indices_0based=selected_primary,
        selected_primary_indices_1based=selected_primary + 1,
        selected_primary_names=np.asarray(primary_names, dtype=str),
        primary_mutual_information=mi_primary[selected_primary],
        polynomial_powers=polynomial.powers_.astype(np.int64),
        selected_final_indices_0based=selected_final,
        selected_final_indices_1based=selected_final + 1,
        selected_final_polynomial_powers=polynomial.powers_[
            selected_final
        ].astype(np.int64),
        selected_final_names=np.asarray(final_names, dtype=str),
        selected_final_mutual_information=mi_final[selected_final],
        transformed_batch1_fixed20d=transformed_old,
    )

    summary = {
        "method": (
            "Official frozen batch-1 DTS-OD fixed-20D transform used for "
            "the final batch-2 cross-batch evaluation."
        ),
        "fit_data": {
            "batch": "old",
            "n_varieties": int(len(old)),
            "random_seed": SEED,
        },
        "raw_feature_layout": {
            "total": len(feature_columns),
            "texture_380d": {
                "attribute_blocks": 5,
                "each_block": (
                    "38 CKtex features followed by 38 SHtex features "
                    "(76D per attribute)"
                ),
            },
            "spectral_76d": {
                "diff": "columns 380:418 (0-based)",
                "ratio": "columns 418:456 (0-based)",
            },
        },
        "standardization": {
            "texture": (
                "StandardScaler fitted separately on each 5 x 76D "
                "attribute block"
            ),
            "spectral": (
                "Separate StandardScaler fitted on Diff 38D and Ratio 38D"
            ),
            "means_and_scales_file": NPZ_PATH.name,
        },
        "pca": {
            "texture_components_shape": [32, 380],
            "spectral_components_shape": [16, 76],
            "texture_explained_variance_sum": float(
                texture_pca.explained_variance_ratio_.sum()
            ),
            "spectral_explained_variance_sum": float(
                spectral_pca.explained_variance_ratio_.sum()
            ),
        },
        "orthogonal_decoupling": {
            "projection_W_shape": list(projection.shape),
            "input_dim": 48,
            "orthogonal_dim": 16,
        },
        "mi_selection": {
            "primary_input_dim": 48,
            "primary_keep": 40,
            "primary_indices_0based": selected_primary.tolist(),
            "primary_indices_1based": (selected_primary + 1).tolist(),
            "primary_names": primary_names,
            "polynomial_total_dim": int(polynomial_old.shape[1]),
            "final_keep": 20,
            "final_indices_0based": selected_final.tolist(),
            "final_indices_1based": (selected_final + 1).tolist(),
            "final_names": final_names,
            "final_categories": final_categories,
        },
        "verification": {
            "transformed_batch1_shape": list(transformed_old.shape),
            "max_abs_difference_vs_exported_fixed20d": (
                max_abs_difference_vs_export
            ),
        },
        "outputs": {
            "npz": NPZ_PATH.name,
            "json": JSON_PATH.name,
            "selected_primary_csv": PRIMARY_CSV_PATH.name,
            "selected_final_csv": FINAL_CSV_PATH.name,
        },
    }
    JSON_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    pd.DataFrame(
        {
            "selection_order": np.arange(1, len(selected_primary) + 1),
            "orthogonal_index_0based": selected_primary,
            "orthogonal_index_1based": selected_primary + 1,
            "feature_name": primary_names,
            "mutual_information": mi_primary[selected_primary],
        }
    ).to_csv(PRIMARY_CSV_PATH, index=False, encoding="utf-8-sig")

    pd.DataFrame(
        {
            "output_index_0based": np.arange(20),
            "output_index_1based": np.arange(1, 21),
            "interaction_index_0based": selected_final,
            "interaction_index_1based": selected_final + 1,
            "feature_name": final_names,
            "category": final_categories,
            "mutual_information": mi_final[selected_final],
        }
    ).to_csv(FINAL_CSV_PATH, index=False, encoding="utf-8-sig")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved:", NPZ_PATH)
    print("saved:", JSON_PATH)
    print("saved:", PRIMARY_CSV_PATH)
    print("saved:", FINAL_CSV_PATH)


if __name__ == "__main__":
    main()
