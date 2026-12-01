"""Extract 38D spectral-image and 190D GLCM features using a common leaf mask.

The near-infrared channel is thresholded to define one binary leaf mask for
all 19 bands. Images and the mask are cropped to the same bounding rectangle,
and only valid leaf pixels are used for spectral-image statistics,
normalization, and masked GLCM calculation.
"""

import concurrent.futures
import os
import pickle
import re
import time

import numpy as np
from skimage.feature import graycoprops
from skimage.filters import threshold_otsu
from skimage.transform import resize


# 输入和输出目录均可通过环境变量覆盖。
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC_DIR = os.environ.get("HIPS_SRC_DIR", "/Volumes/Expansion/7.29naiyanbuchong")
OUTPUT_DIR = os.environ.get(
    "FEATURE_OUTPUT_DIR", os.path.join(ROOT, "final_pipeline", "outputs")
)
BATCH_LABEL = os.environ.get("BATCH_LABEL", "").strip()
PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
# 默认使用最后一个波段，即 970 nm 近红外波段。
NIR_BAND_INDEX = int(os.environ.get("MASK_BAND_INDEX", "18"))
GLCM_DISTANCES = (1, 3)
# Axis-aligned offsets corresponding to 0, 45, 90, and 135 degrees.
GLCM_ANGLE_OFFSETS = ((0, 1), (-1, 1), (-1, 0), (-1, -1))
LIMIT = int(os.environ.get("LIMIT", "0"))
WORKERS = int(os.environ.get("WORKERS", "2"))


def parse_filename(fname):
    m = re.match(r"^(?P<variety>.*?)(?P<ck>ck)?-(?P<num>\d+)\.hips$", fname, re.I)
    if not m:
        return None
    return {
        "file": fname,
        "variety": m.group("variety"),
        "treatment": "CK" if m.group("ck") else "NaCl",
        "num": int(m.group("num")),
    }


def read_hips(filepath):
    with open(filepath, "rb") as f:
        content = f.read()
    cap = content.find(b"Capture")
    end = content.find(b"\r\n\r\n", cap)
    if end == -1:
        end = content.find(b"\n\n", cap)
    if end == -1:
        end = cap + 500
    data_start = end + 4 if content[end : end + 4] == b"\r\n\r\n" else end + 2
    pixel_data = content[data_start : data_start + 19 * 2992 * 2992 * 2]
    return np.frombuffer(pixel_data, dtype=np.uint16).reshape(19, 2992, 2992).astype(
        np.float32
    )


def make_leaf_mask(img):
    """Build one mask from the NIR channel for all spectral bands."""
    nir = img[NIR_BAND_INDEX]
    positive = nir[nir > 0]
    if positive.size == 0:
        return np.zeros(nir.shape, dtype=bool)
    threshold = float(threshold_otsu(positive))
    return nir >= max(threshold, 1.0)


def extract_spectral_image_features(img, leaf_mask):
    """在每个波段计算叶片 ROI 内的图像均值和标准差。"""
    features = np.zeros(38, dtype=np.float32)
    for ch in range(19):
        valid = leaf_mask & (img[ch] > 0)
        leaf = img[ch][valid]
        if len(leaf) >= 100:
            features[2 * ch] = leaf.mean()
            features[2 * ch + 1] = leaf.std()
    return features


def masked_glcm(q, mask):
    """只用叶片掩膜内部的像素对构建对称 GLCM。"""
    levels = 16
    cooccurrence = np.zeros(
        (levels, levels, len(GLCM_DISTANCES), len(GLCM_ANGLE_OFFSETS)),
        dtype=np.float64,
    )
    height, width = q.shape

    for distance_index, distance in enumerate(GLCM_DISTANCES):
        for angle_index, (base_dy, base_dx) in enumerate(GLCM_ANGLE_OFFSETS):
            dy = distance * base_dy
            dx = distance * base_dx

            y1 = slice(max(0, -dy), min(height, height - dy))
            y2 = slice(max(0, dy), min(height, height + dy))
            x1 = slice(max(0, -dx), min(width, width - dx))
            x2 = slice(max(0, dx), min(width, width + dx))

            q1 = q[y1, x1]
            q2 = q[y2, x2]
            valid = mask[y1, x1] & mask[y2, x2]
            if not valid.any():
                continue

            np.add.at(
                cooccurrence[:, :, distance_index, angle_index],
                (q1[valid], q2[valid]),
                1,
            )
            np.add.at(
                cooccurrence[:, :, distance_index, angle_index],
                (q2[valid], q1[valid]),
                1,
            )
            total = cooccurrence[:, :, distance_index, angle_index].sum()
            if total:
                cooccurrence[:, :, distance_index, angle_index] /= total

    return cooccurrence


def extract_glcm(img, leaf_mask):
    """按 19 个波段分别计算 5 种 GLCM 属性的均值和标准差。"""
    features = np.zeros(190, dtype=np.float32)
    if leaf_mask.sum() < 100:
        return features

    rows, cols = np.where(leaf_mask)
    rmin, rmax = rows.min(), rows.max()
    cmin, cmax = cols.min(), cols.max()
    if rmax - rmin + 1 <= 4 or cmax - cmin + 1 <= 4:
        return features

    mask_crop = leaf_mask[rmin : rmax + 1, cmin : cmax + 1]
    resized_mask = resize(
        mask_crop.astype(np.float32),
        (128, 128),
        order=0,
        anti_aliasing=False,
        preserve_range=True,
    ) > 0.5

    for ch in range(19):
        crop = img[ch, rmin : rmax + 1, cmin : cmax + 1]
        resized = resize(
            crop,
            (128, 128),
            anti_aliasing=True,
            preserve_range=True,
        )
        valid = resized_mask & (resized > 0)
        if valid.sum() < 100:
            continue

        values = resized[valid]
        mn, mx = values.min(), values.max()
        if mx - mn < 1e-6:
            continue

        q = np.zeros(resized.shape, dtype=np.uint8)
        q[valid] = (((resized[valid] - mn) / (mx - mn)) * 15).astype(
            np.uint8
        )
        g = masked_glcm(q, resized_mask)
        for pi, prop in enumerate(PROPS):
            vals = graycoprops(g, prop).ravel()
            features[ch * 10 + pi * 2] = vals.mean()
            features[ch * 10 + pi * 2 + 1] = vals.std()
    return features


def process_one(rec):
    """处理一张 HIPS 图像，输出光谱图像统计量和 GLCM 特征。"""
    fpath = os.path.join(SRC_DIR, rec["file"])
    img = read_hips(fpath)
    leaf_mask = make_leaf_mask(img)
    return {
        "idx": rec["idx"],
        "variety": rec["variety"],
        "num": rec["num"],
        "treatment": rec["treatment"],
        "spectral_image_features": extract_spectral_image_features(img, leaf_mask),
        "glcm": extract_glcm(img, leaf_mask),
    }


def main():
    """扫描批次目录并写出逐图特征 pickle。"""
    if not BATCH_LABEL:
        raise SystemExit(
            "Set BATCH_LABEL to '41品种' or '68品种' before running this script."
        )
    files = sorted(f for f in os.listdir(SRC_DIR) if f.lower().endswith(".hips"))
    records = []
    for f in files:
        parsed = parse_filename(f)
        if parsed is None:
            raise ValueError(f"Cannot parse filename: {f}")
        parsed["idx"] = len(records)
        records.append(parsed)
    if LIMIT:
        records = records[:LIMIT]

    spectral_path = os.path.join(
        OUTPUT_DIR, f"{BATCH_LABEL}_spectral_image_features_per_image.pkl"
    )
    gl_path = os.path.join(OUTPUT_DIR, f"{BATCH_LABEL}_glcm_per_image.pkl")
    existing_ref = []
    existing_gl = []
    done_idx = set()
    if os.path.exists(spectral_path) and os.path.exists(gl_path):
        with open(spectral_path, "rb") as f:
            existing_ref = pickle.load(f)
        with open(gl_path, "rb") as f:
            existing_gl = pickle.load(f)
        done_idx = {r["idx"] for r in existing_ref}
        print(f"resume: {len(done_idx)} already processed", flush=True)

    # 已完成的 idx 会跳过，便于中断后继续运行。
    pending = [r for r in records if r["idx"] not in done_idx]
    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(process_one, rec): rec["idx"] for rec in pending}
        done = 0
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())
            done += 1
            if done % 25 == 0:
                print(
                    f"processed {done}/{len(pending)}, "
                    f"elapsed {time.time() - t0:.1f}s",
                    flush=True,
                )
                merged = existing_ref + [
                    {
                        "idx": r["idx"],
                        "variety": r["variety"],
                        "num": r["num"],
                        "treatment": r["treatment"],
                        "spectral_image_features": r["spectral_image_features"],
                    }
                    for r in results
                ]
                merged_gl = existing_gl + [
                    {
                        "idx": r["idx"],
                        "variety": r["variety"],
                        "num": r["num"],
                        "treatment": r["treatment"],
                        "glcm": r["glcm"],
                    }
                    for r in results
                ]
                with open(spectral_path, "wb") as f:
                    pickle.dump(merged, f)
                with open(gl_path, "wb") as f:
                    pickle.dump(merged_gl, f)

    results.sort(key=lambda x: x["idx"])
    ref = existing_ref + [
        {
            "idx": r["idx"],
            "variety": r["variety"],
            "num": r["num"],
            "treatment": r["treatment"],
            "spectral_image_features": r["spectral_image_features"],
        }
        for r in results
    ]
    gl = existing_gl + [
        {
            "idx": r["idx"],
            "variety": r["variety"],
            "num": r["num"],
            "treatment": r["treatment"],
            "glcm": r["glcm"],
        }
        for r in results
    ]
    ref.sort(key=lambda x: x["idx"])
    gl.sort(key=lambda x: x["idx"])
    with open(spectral_path, "wb") as f:
        pickle.dump(ref, f)
    with open(gl_path, "wb") as f:
        pickle.dump(gl, f)
    print(f"done {len(ref)} files, saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
