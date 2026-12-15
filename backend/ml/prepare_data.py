"""Task 2: Data pipeline, EDA, cleaning, deduplication, and leak-free stratified splitting
across both downloaded datasets (RDD.v8i.yolov8.zip + damage_road.zip).
"""
import hashlib
import json
import os
import random
import xml.etree.ElementTree as ET
import zipfile
from typing import Dict, List, Tuple
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ML_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(ML_DIR, "data", "raw")
EXTRACT_DIR = os.path.join(ML_DIR, "data", "extracted")
PROC_DIR = os.path.join(ML_DIR, "data", "processed")
CROPS_DIR = os.path.join(PROC_DIR, "crops")
EVAL_DIR = os.path.join(ML_DIR, "evaluation_outputs")

os.makedirs(EXTRACT_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(CROPS_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)


def normalize_class_name(raw_name: str) -> str:
    s = str(raw_name).strip().lower().replace(" ", "_").replace("-", "_")
    if s in ("pothole_water", "pothole_water_m"):
        return "waterlogged_pothole"
    if s in ("damage", "surface_damage"):
        return "surface_damage"
    if "pothole" in s:
        return "pothole"
    if "crack" in s:
        return "crack"
    return s


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def extract_archives() -> List[str]:
    extracted_roots = []
    if not os.path.exists(RAW_DIR):
        return extracted_roots
    for fname in sorted(os.listdir(RAW_DIR)):
        if not fname.endswith(".zip"):
            continue
        zpath = os.path.join(RAW_DIR, fname)
        if not zipfile.is_zipfile(zpath):
            print(f"Skipping invalid/incomplete zip: {zpath}")
            continue
        target = os.path.join(EXTRACT_DIR, os.path.splitext(fname)[0])
        if not os.path.exists(target) or len(os.listdir(target)) == 0:
            print(f"Extracting {zpath} -> {target}")
            os.makedirs(target, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(target)
        extracted_roots.append(target)
    return extracted_roots


def find_yolo_roots(root_dir: str) -> List[str]:
    roots = []
    for cur, _dirs, files in os.walk(root_dir):
        if "data.yaml" in files:
            roots.append(cur)
    return roots


def _save_crop_record(
    img_rgb: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    cls_name: str,
    img_hash: str,
    box_idx: int,
    dataset_tag: str,
) -> Dict | None:
    h_img, w_img = img_rgb.shape[:2]
    box_w = x2 - x1
    box_h = y2 - y1
    if box_w < 28 or box_h < 28:
        return None

    # 20% context margin around defect
    pad_x = max(14.0, box_w * 0.20)
    pad_y = max(14.0, box_h * 0.20)
    cx1 = int(max(0, np.floor(x1 - pad_x)))
    cy1 = int(max(0, np.floor(y1 - pad_y)))
    cx2 = int(min(w_img, np.ceil(x2 + pad_x)))
    cy2 = int(min(h_img, np.ceil(y2 + pad_y)))

    crop = img_rgb[cy1:cy2, cx1:cx2]
    if crop.shape[0] < 32 or crop.shape[1] < 32:
        return None

    crop_fname = f"{dataset_tag}_{img_hash[:10]}_b{box_idx}_{cls_name}.jpg"
    crop_path = os.path.join(CROPS_DIR, crop_fname)
    if not os.path.exists(crop_path):
        Image.fromarray(crop).save(crop_path, quality=92)

    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_density = float(np.sqrt(gx * gx + gy * gy).mean())

    return {
        "image_path": os.path.relpath(crop_path, ML_DIR),
        "label": cls_name,
        "dataset_source": dataset_tag,
        "source_group": img_hash,
        "box_area": int(box_w * box_h),
        "width": int(crop.shape[1]),
        "height": int(crop.shape[0]),
        "aspect_ratio": round(float(crop.shape[1]) / max(1.0, float(crop.shape[0])), 3),
        "brightness": round(float(gray.mean()), 2),
        "contrast": round(float(gray.std()), 2),
        "edge_density": round(edge_density, 2),
    }


def parse_yolo_dataset(yolo_root: str, seen_hashes: set) -> Tuple[List[Dict], Dict[str, int]]:
    yaml_path = os.path.join(yolo_root, "data.yaml")
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names = cfg.get("names", [])
    if isinstance(names, dict):
        id_to_name = {int(k): normalize_class_name(v) for k, v in names.items()}
    else:
        id_to_name = {i: normalize_class_name(v) for i, v in enumerate(names)}

    print(f"Found YOLO dataset at {yolo_root} | classes: {id_to_name}")
    stats = {"raw_images": 0, "duplicate_images_skipped": 0, "corrupt_images": 0, "missing_labels": 0, "empty_labels": 0, "tiny_boxes_skipped": 0}
    records = []

    for cur, _dirs, files in os.walk(yolo_root):
        if os.path.basename(cur).lower() != "images":
            continue
        labels_dir = os.path.join(os.path.dirname(cur), "labels")
        for img_file in sorted(files):
            if not img_file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                continue
            stats["raw_images"] += 1
            img_path = os.path.join(cur, img_file)
            try:
                with open(img_path, "rb") as fb:
                    h = md5_bytes(fb.read())
                if h in seen_hashes:
                    stats["duplicate_images_skipped"] += 1
                    continue
                seen_hashes.add(h)
                with Image.open(img_path) as im:
                    img_rgb = np.array(im.convert("RGB"))
                h_img, w_img = img_rgb.shape[:2]
            except Exception:
                stats["corrupt_images"] += 1
                continue

            stem = os.path.splitext(img_file)[0]
            lbl_path = os.path.join(labels_dir, stem + ".txt")
            if not os.path.exists(lbl_path):
                stats["missing_labels"] += 1
                continue

            with open(lbl_path, "r", encoding="utf-8") as lf:
                lines = [ln.strip() for ln in lf if ln.strip()]
            if not lines:
                stats["empty_labels"] += 1
                continue

            for box_idx, ln in enumerate(lines):
                parts = ln.split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                if cls_id not in id_to_name:
                    continue
                cls_name = id_to_name[cls_id]
                coords = [float(x) for x in parts[1:]]
                if len(coords) == 4:
                    cx, cy, bw, bh = coords
                    x1, y1 = (cx - bw / 2.0) * w_img, (cy - bh / 2.0) * h_img
                    x2, y2 = (cx + bw / 2.0) * w_img, (cy + bh / 2.0) * h_img
                else:
                    xs = [coords[i] * w_img for i in range(0, len(coords) - 1, 2)]
                    ys = [coords[i] * h_img for i in range(1, len(coords), 2)]
                    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)

                rec = _save_crop_record(img_rgb, x1, y1, x2, y2, cls_name, h, box_idx, "rdd")
                if rec is None:
                    stats["tiny_boxes_skipped"] += 1
                else:
                    records.append(rec)

    return records, stats


def parse_voc_xml_dataset(root_dir: str, seen_hashes: set) -> Tuple[List[Dict], Dict[str, int]]:
    """Parse Pascal VOC XML dataset (damage_road.zip)."""
    stats = {"raw_images": 0, "duplicate_images_skipped": 0, "corrupt_images": 0, "missing_labels": 0, "tiny_boxes_skipped": 0}
    records = []

    for cur, _dirs, files in os.walk(root_dir):
        xml_files = sorted(f for f in files if f.lower().endswith(".xml"))
        if not xml_files:
            continue
        print(f"Found Pascal VOC XML dataset at {cur} ({len(xml_files)} XMLs)")
        for xf in xml_files:
            stem = os.path.splitext(xf)[0]
            img_path = None
            for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                cand = os.path.join(cur, stem + ext)
                if os.path.exists(cand):
                    img_path = cand
                    break
            if img_path is None:
                stats["missing_labels"] += 1
                continue

            stats["raw_images"] += 1
            try:
                with open(img_path, "rb") as fb:
                    h = md5_bytes(fb.read())
                if h in seen_hashes:
                    stats["duplicate_images_skipped"] += 1
                    continue
                seen_hashes.add(h)
                with Image.open(img_path) as im:
                    img_rgb = np.array(im.convert("RGB"))
            except Exception:
                stats["corrupt_images"] += 1
                continue

            try:
                tree = ET.parse(os.path.join(cur, xf))
                root = tree.getroot()
                for box_idx, obj in enumerate(root.findall("object")):
                    raw_cls = obj.findtext("name", "").strip()
                    cls_name = normalize_class_name(raw_cls)
                    bb = obj.find("bndbox")
                    if bb is None:
                        continue
                    x1 = float(bb.findtext("xmin", "0"))
                    y1 = float(bb.findtext("ymin", "0"))
                    x2 = float(bb.findtext("xmax", "0"))
                    y2 = float(bb.findtext("ymax", "0"))
                    rec = _save_crop_record(img_rgb, x1, y1, x2, y2, cls_name, h, box_idx, "dmg")
                    if rec is None:
                        stats["tiny_boxes_skipped"] += 1
                    else:
                        records.append(rec)
            except Exception:
                stats["corrupt_images"] += 1

    return records, stats


def stratified_group_split(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free stratified train (~70%) / val (~15%) / test (~15%) splits grouped by source_group."""
    sgkf_test = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    trainval_idx, test_idx = next(sgkf_test.split(df, df["label"], df["source_group"]))

    df = df.copy()
    df["split"] = "train"
    df.iloc[test_idx, df.columns.get_loc("split")] = "test"

    tv_df = df.iloc[trainval_idx].reset_index(drop=True)
    sgkf_val = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    _, val_rel_idx = next(sgkf_val.split(tv_df, tv_df["label"], tv_df["source_group"]))
    val_groups = set(tv_df.iloc[val_rel_idx]["source_group"].tolist())
    df.loc[df["source_group"].isin(val_groups) & (df["split"] != "test"), "split"] = "val"

    g_train = set(df[df["split"] == "train"]["source_group"])
    g_val = set(df[df["split"] == "val"]["source_group"])
    g_test = set(df[df["split"] == "test"]["source_group"])
    assert len(g_train & g_val) == 0, "Leakage between train and val!"
    assert len(g_train & g_test) == 0, "Leakage between train and test!"
    assert len(g_val & g_test) == 0, "Leakage between val and test!"
    return df


def generate_eda_plots(df: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-darkgrid")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    counts = df["label"].value_counts()
    colors = plt.cm.tab10(np.linspace(0, 1, len(counts)))
    axes[0].bar(counts.index, counts.values, color=colors)
    axes[0].set_title("Overall Defect Class Distribution", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Sample Count")
    axes[0].tick_params(axis="x", rotation=20)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + max(counts.values) * 0.015, str(v), ha="center", fontweight="bold", fontsize=9)

    split_ct = pd.crosstab(df["label"], df["split"])[["train", "val", "test"]]
    split_ct.plot(kind="bar", stacked=True, ax=axes[1], color=["#38bdf8", "#a78bfa", "#22c55e"])
    axes[1].set_title("Stratified Group Split Distribution (Zero Leakage)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Samples")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, "eda_class_distribution.png"), dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for col, title, ax in [
        ("aspect_ratio", "Crop Aspect Ratio (W/H) by Class", axes[0]),
        ("brightness", "Mean Luminance by Class", axes[1]),
        ("edge_density", "Sobel Edge Density (DaPE Cue)", axes[2]),
    ]:
        data_by_cls = [df[df["label"] == c][col].clip(upper=df[col].quantile(0.98)).values for c in counts.index]
        ax.boxplot(data_by_cls, tick_labels=[c.replace("_", "\n") for c in counts.index], patch_artist=True)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", labelsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, "eda_image_properties.png"), dpi=160)
    plt.close()

    classes = sorted(df["label"].unique())
    n_cls = len(classes)
    n_cols = 4
    fig, axes = plt.subplots(n_cls, n_cols, figsize=(12, 2.8 * n_cls))
    if n_cls == 1:
        axes = np.expand_dims(axes, axis=0)
    for r, cls in enumerate(classes):
        sub = df[df["label"] == cls].sample(n=min(n_cols, len(df[df["label"] == cls])), random_state=SEED)
        for c in range(n_cols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(sub):
                p = os.path.join(ML_DIR, sub.iloc[c]["image_path"])
                img = Image.open(p).resize((224, 224))
                ax.imshow(img)
                if c == 0:
                    ax.set_title(f"{cls} (n={counts[cls]})", fontsize=10, fontweight="bold", loc="left")
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, "eda_sample_grid.png"), dpi=150)
    plt.close()


def main():
    roots = extract_archives()
    seen_hashes = set()
    all_records: List[Dict] = []
    all_stats: Dict[str, Dict] = {}

    for root in roots:
        yolo_roots = find_yolo_roots(root)
        if yolo_roots:
            for yr in yolo_roots:
                recs, st = parse_yolo_dataset(yr, seen_hashes)
                all_records.extend(recs)
                all_stats[os.path.basename(root)] = st
        else:
            recs, st = parse_voc_xml_dataset(root, seen_hashes)
            all_records.extend(recs)
            all_stats[os.path.basename(root)] = st

    if not all_records:
        raise RuntimeError("No valid road damage samples extracted from raw archives.")

    df = pd.DataFrame(all_records)
    print("Raw extracted crop counts:\n", df["label"].value_counts())

    # Keep classes with >= 50 clean crops; select top-1000 largest/clearest crops per majority class
    # so minority classes aren't drowned out and training remains fast & well-balanced
    vc = df["label"].value_counts()
    keep_classes = vc[vc >= 50].index.tolist()
    dropped = vc[vc < 50].to_dict()
    df = df[df["label"].isin(keep_classes)].reset_index(drop=True)

    capped_frames = []
    for cls_name, grp in df.groupby("label"):
        if len(grp) > 1000:
            # Prefer larger bounding boxes (clearer visual defect patterns)
            grp = grp.sort_values("box_area", ascending=False).head(1000)
        capped_frames.append(grp)
    df = pd.concat(capped_frames, ignore_index=True)

    df = stratified_group_split(df)
    class_names = sorted(df["label"].unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(class_names)}
    df["label_idx"] = df["label"].map(label_to_idx)

    splits_csv = os.path.join(PROC_DIR, "splits.csv")
    df.to_csv(splits_csv, index=False)

    generate_eda_plots(df)

    split_counts = df["split"].value_counts().to_dict()
    class_counts = df["label"].value_counts().to_dict()
    imbalance_ratio = round(max(class_counts.values()) / max(1, min(class_counts.values())), 2)

    summary = {
        "total_samples": int(len(df)),
        "num_classes": len(class_names),
        "class_names": class_names,
        "class_counts": {k: int(v) for k, v in class_counts.items()},
        "split_counts": {k: int(v) for k, v in split_counts.items()},
        "imbalance_ratio": imbalance_ratio,
        "missing_values_in_metadata": int(df.isna().sum().sum()),
        "raw_stats": all_stats,
        "dropped_rare_classes": {k: int(v) for k, v in dropped.items()},
        "seed": SEED,
        "leakage_verified": True,
    }
    with open(os.path.join(PROC_DIR, "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Data preparation complete!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
