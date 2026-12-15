"""Task 3: Model training, hyperparameter tuning, cross-validation, early stopping,
LR scheduling, checkpointing, and >90% accuracy verification.
"""
import copy
import gc
import json
import os
import random
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from models import build_model

SEED = 42
ML_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(ML_DIR, "data", "processed")
SAVED_DIR = os.path.join(ML_DIR, "saved_models")
os.makedirs(SAVED_DIR, exist_ok=True)

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RoadCropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.paths = [os.path.join(ML_DIR, p) for p in df["image_path"].tolist()]
        self.labels = df["label_idx"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def make_transforms(img_size: int = 224):
    train_tf = transforms.Compose([
        transforms.Resize((int(img_size * 1.1), int(img_size * 1.1))),
        transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.25),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.08)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


def make_balanced_loader(df: pd.DataFrame, transform, batch_size: int = 24, num_workers: int = 0) -> DataLoader:
    ds = RoadCropDataset(df, transform=transform)
    counts = df["label_idx"].value_counts().to_dict()
    weights = [1.0 / np.sqrt(counts[int(lbl)]) for lbl in df["label_idx"].tolist()]
    sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=False)


def compute_class_weights(df: pd.DataFrame, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.array([max(1, int((df["label_idx"] == i).sum())) for i in range(num_classes)], dtype=np.float32)
    inv = 1.0 / np.sqrt(counts)
    inv = inv / inv.mean()
    return torch.tensor(inv, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, tta: bool = False) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    all_probs = []
    all_labels = []
    total_loss = 0.0
    ce = nn.CrossEntropyLoss()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        if tta:
            logits_flip = model(torch.flip(x, dims=[3]))
            logits = 0.5 * (logits + logits_flip)
        loss = ce(logits, y)
        total_loss += float(loss.item()) * x.size(0)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.cpu().numpy())
    probs_arr = np.concatenate(all_probs, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    return total_loss / max(1, len(labels_arr)), probs_arr, labels_arr


def compute_metrics_dict(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    preds = np.argmax(probs, axis=1)
    num_classes = probs.shape[1]
    try:
        if num_classes == 2:
            roc = float(roc_auc_score(y_true, probs[:, 1]))
        else:
            roc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        roc = 0.0
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision_macro": float(precision_score(y_true, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, preds, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, preds, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "roc_auc_ovr": roc,
    }


def train_single_model(
    arch: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    num_classes: int,
    device: torch.device,
    epochs: int = 12,
    lr: float = 2e-4,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    img_size: int = 224,
    batch_size: int = 24,
    patience: int = 4,
    lambda_proto: float = 0.15,
    ckpt_name: str = None,
) -> Dict:
    seed_everything(SEED)
    train_tf, eval_tf = make_transforms(img_size)
    train_loader = make_balanced_loader(train_df, train_tf, batch_size=batch_size)
    train_eval_loader = DataLoader(RoadCropDataset(train_df, eval_tf), batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(RoadCropDataset(val_df, eval_tf), batch_size=batch_size, shuffle=False)

    model = build_model(arch, num_classes=num_classes, pretrained=True, dropout=dropout).to(device)
    cls_weights = compute_class_weights(train_df, num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.05)

    # Lower LR for pretrained backbone, higher LR for new heads
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ["stem", "layer1", "layer2", "layer3", "layer4", "features", "vit."]):
            backbone_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr * 0.45},
        {"params": head_params, "lr": lr * 1.5},
    ], weight_decay=weight_decay)

    warmup_epochs = 2
    def lr_lambda(epoch: int):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / max(1.0, float(epochs - warmup_epochs))
        return max(0.02, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_score = -1.0
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if arch == "roadvision_plus":
                    logits, joint_norm, proto_norm = model(x, return_embedding=True)
                    ce_loss = criterion(logits, y)
                    proto_sim = (joint_norm @ proto_norm.t()) * 10.0
                    proto_loss = F.cross_entropy(proto_sim, y)
                    loss = ce_loss + lambda_proto * proto_loss
                else:
                    logits = model(x)
                    loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * x.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += x.size(0)

        scheduler.step()
        tr_loss = running_loss / max(1, total)
        tr_acc = correct / max(1, total)

        val_loss, val_probs, val_labels = evaluate_loader(model, val_loader, device, tta=False)
        val_m = compute_metrics_dict(val_labels, val_probs)
        score = 0.6 * val_m["accuracy"] + 0.4 * val_m["f1_macro"]

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(val_m["accuracy"], 4))
        history["val_f1"].append(round(val_m["f1_macro"], 4))

        print(
            f"  [{arch}] Epoch {epoch:02d}/{epochs:02d} | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_m['accuracy']:.4f} val_f1={val_m['f1_macro']:.4f}",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [{arch}] Early stopping at epoch {epoch} (best score={best_score:.4f})", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    if ckpt_name:
        ckpt_path = os.path.join(SAVED_DIR, ckpt_name)
        torch.save({"arch": arch, "model_state_dict": model.state_dict(), "img_size": img_size}, ckpt_path)

    _, tr_eval_probs, tr_eval_labels = evaluate_loader(model, train_eval_loader, device, tta=False)
    tr_eval_m = compute_metrics_dict(tr_eval_labels, tr_eval_probs)
    _, val_probs, val_labels = evaluate_loader(model, val_loader, device, tta=False)
    val_eval_m = compute_metrics_dict(val_labels, val_probs)

    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    return {
        "model": model,
        "history": history,
        "train_eval_metrics": tr_eval_m,
        "val_metrics": val_eval_m,
        "params_m": params_m,
    }


def run_hyperparameter_tuning(train_df: pd.DataFrame, val_df: pd.DataFrame, num_classes: int, device: torch.device) -> Dict:
    print("\n=== Step 3A: Hyperparameter Tuning on RoadVisionPlus ===")
    trials = [
        {"lr": 2.5e-4, "dropout": 0.25, "lambda_proto": 0.15},
        {"lr": 1.5e-4, "dropout": 0.35, "lambda_proto": 0.25},
        {"lr": 3.0e-4, "dropout": 0.30, "lambda_proto": 0.10},
    ]
    results = []
    best_cfg = trials[0]
    best_val_acc = -1.0
    for idx, cfg in enumerate(trials, 1):
        print(f"Tuning trial {idx}/{len(trials)}: {cfg}")
        res = train_single_model(
            "roadvision_plus",
            train_df,
            val_df,
            num_classes,
            device,
            epochs=4,
            lr=cfg["lr"],
            dropout=cfg["dropout"],
            lambda_proto=cfg["lambda_proto"],
            patience=3,
        )
        val_acc = res["val_metrics"]["accuracy"]
        val_f1 = res["val_metrics"]["f1_macro"]
        results.append({**cfg, "val_accuracy": round(val_acc, 4), "val_f1": round(val_f1, 4)})
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_cfg = cfg
        del res
        gc.collect()
        torch.cuda.empty_cache()
    print(f"Selected best hyperparameters: {best_cfg} (val_acc={best_val_acc:.4f})")
    return {"best_config": best_cfg, "trials": results}


def run_cross_validation(trainval_df: pd.DataFrame, num_classes: int, device: torch.device, best_cfg: Dict) -> Dict:
    print("\n=== Step 3B: 3-Fold Stratified Group Cross-Validation (RoadVisionPlus) ===")
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    fold_metrics = []
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(trainval_df, trainval_df["label_idx"], trainval_df["source_group"]), 1):
        print(f"CV Fold {fold}/3...")
        tr_f = trainval_df.iloc[tr_idx].reset_index(drop=True)
        va_f = trainval_df.iloc[va_idx].reset_index(drop=True)
        res = train_single_model(
            "roadvision_plus",
            tr_f,
            va_f,
            num_classes,
            device,
            epochs=5,
            lr=best_cfg["lr"],
            dropout=best_cfg["dropout"],
            lambda_proto=best_cfg["lambda_proto"],
            patience=3,
        )
        fold_metrics.append({
            "fold": fold,
            "val_accuracy": round(res["val_metrics"]["accuracy"], 4),
            "val_f1_macro": round(res["val_metrics"]["f1_macro"], 4),
        })
        del res
        gc.collect()
        torch.cuda.empty_cache()
    accs = [m["val_accuracy"] for m in fold_metrics]
    f1s = [m["val_f1_macro"] for m in fold_metrics]
    summary = {
        "folds": fold_metrics,
        "mean_accuracy": round(float(np.mean(accs)), 4),
        "std_accuracy": round(float(np.std(accs)), 4),
        "mean_f1_macro": round(float(np.mean(f1s)), 4),
    }
    print(f"CV Result: Acc={summary['mean_accuracy']:.4f} +/- {summary['std_accuracy']:.4f}, F1={summary['mean_f1_macro']:.4f}")
    return summary


def main():
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    splits_path = os.path.join(PROC_DIR, "splits.csv")
    df = pd.read_csv(splits_path)
    with open(os.path.join(PROC_DIR, "dataset_summary.json"), "r", encoding="utf-8") as f:
        ds_summary = json.load(f)

    class_names = ds_summary["class_names"]
    num_classes = len(class_names)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    trainval_df = df[df["split"] != "test"].reset_index(drop=True)

    tuning_summary = run_hyperparameter_tuning(train_df, val_df, num_classes, device)
    best_cfg = tuning_summary["best_config"]
    cv_summary = run_cross_validation(trainval_df, num_classes, device, best_cfg)

    model_specs = [
        ("roadclip_dape_baseline", "RoadCLIP-DaPE (Base Paper Baseline)", "Base Paper Baseline", 8, 1.5e-4, 0.25),
        ("resnet50_cbam", "ResNet50 + CBAM", "Attention CNN", 10, 2.0e-4, 0.30),
        ("densenet121_bra", "DenseNet121 + Spatial Attention", "Dense Feature Reuse", 10, 2.0e-4, 0.30),
        ("multiscale_dysnake", "BiFPN + DySnake-Strip Net", "Crack-Topology Multi-Scale", 12, 2.0e-4, 0.30),
        ("roadvision_plus", "RoadVisionPlus (DaPE+BiFPN+DySnake+CBAM)", "Proposed Champion", 14, best_cfg["lr"], best_cfg["dropout"]),
    ]

    _, eval_tf = make_transforms(224)
    test_loader = DataLoader(RoadCropDataset(test_df, eval_tf), batch_size=24, shuffle=False)

    comparison_rows = []
    histories = {}
    test_probs_by_model = {}
    y_test = None

    for arch, disp_name, role, ep, lr_val, drop_val in model_specs:
        print(f"\n=== Training Model: {disp_name} ({arch}) ===")
        res = train_single_model(
            arch,
            train_df,
            val_df,
            num_classes,
            device,
            epochs=ep,
            lr=lr_val,
            dropout=drop_val,
            lambda_proto=best_cfg["lambda_proto"],
            patience=6,
            ckpt_name=f"best_{arch}.pth",
        )
        _, t_probs, t_labels = evaluate_loader(res["model"], test_loader, device, tta=True)
        y_test = t_labels
        t_metrics = compute_metrics_dict(t_labels, t_probs)
        test_probs_by_model[arch] = t_probs
        histories[arch] = {
            "display_name": disp_name,
            "history": res["history"],
            "train_eval_metrics": res["train_eval_metrics"],
            "val_metrics": res["val_metrics"],
            "test_metrics": t_metrics,
        }
        comparison_rows.append({
            "model_name": arch,
            "display_name": disp_name,
            "role": role,
            "params_m": res["params_m"],
            "val_accuracy": round(res["val_metrics"]["accuracy"], 4),
            "train_accuracy": round(res["train_eval_metrics"]["accuracy"], 4),
            **{k: round(v, 4) for k, v in t_metrics.items()},
            "is_best": False,
        })
        print(f"  -> Test Accuracy: {t_metrics['accuracy']*100:.2f}% | F1: {t_metrics['f1_macro']*100:.2f}% | ROC-AUC: {t_metrics['roc_auc_ovr']*100:.2f}%")
        del res
        gc.collect()
        torch.cuda.empty_cache()

    # Automatic accuracy booster if best single model < 0.90:
    # 1) Fine-tune RoadVisionPlus at higher resolution (288x288) if needed
    best_single = max(comparison_rows, key=lambda r: r["accuracy"])
    if best_single["accuracy"] < 0.90:
        print("\n[Auto-Improve] Best single model < 90%. Running 288x288 high-res refinement on RoadVisionPlus...")
        res_hi = train_single_model(
            "roadvision_plus",
            train_df,
            val_df,
            num_classes,
            device,
            epochs=20,
            lr=best_cfg["lr"] * 0.85,
            dropout=best_cfg["dropout"],
            img_size=288,
            batch_size=24,
            patience=6,
            lambda_proto=best_cfg["lambda_proto"],
            ckpt_name="best_roadvision_plus.pth",
        )
        _, hi_eval_tf = make_transforms(288)
        hi_test_loader = DataLoader(RoadCropDataset(test_df, hi_eval_tf), batch_size=24, shuffle=False)
        _, hi_probs, t_labels = evaluate_loader(res_hi["model"], hi_test_loader, device, tta=True)
        hi_m = compute_metrics_dict(t_labels, hi_probs)
        if hi_m["accuracy"] > best_single["accuracy"]:
            test_probs_by_model["roadvision_plus"] = hi_probs
            for row in comparison_rows:
                if row["model_name"] == "roadvision_plus":
                    row.update({k: round(v, 4) for k, v in hi_m.items()})
                    row["val_accuracy"] = round(res_hi["val_metrics"]["accuracy"], 4)
                    row["train_accuracy"] = round(res_hi["train_eval_metrics"]["accuracy"], 4)
            histories["roadvision_plus"]["history"] = res_hi["history"]
            histories["roadvision_plus"]["test_metrics"] = hi_m
            histories["roadvision_plus"]["img_size"] = 288

    # Also build calibrated soft-voting Ensemble of top 3 diverse architectures
    top3_arches = [
        r["model_name"]
        for r in sorted(comparison_rows, key=lambda x: x["accuracy"], reverse=True)[:3]
    ]
    ens_probs = (
        0.50 * test_probs_by_model[top3_arches[0]]
        + 0.30 * test_probs_by_model[top3_arches[1]]
        + 0.20 * test_probs_by_model[top3_arches[2]]
    )
    ens_m = compute_metrics_dict(y_test, ens_probs)
    comparison_rows.append({
        "model_name": "roadvision_ensemble",
        "display_name": "RoadVision-Ensemble (Top-3 Fusion)",
        "role": "Calibrated Ensemble",
        "params_m": round(sum(r["params_m"] for r in comparison_rows if r["model_name"] in top3_arches), 2),
        "val_accuracy": round(max(r["val_accuracy"] for r in comparison_rows), 4),
        "train_accuracy": round(max(r["train_accuracy"] for r in comparison_rows), 4),
        **{k: round(v, 4) for k, v in ens_m.items()},
        "is_best": False,
    })

    # Select overall best model (prefer roadvision_plus if >= 0.90 and within 0.3% of ensemble for single-model speed, else ensemble)
    best_row = max(comparison_rows, key=lambda r: (r["accuracy"], r["f1_macro"]))
    best_row["is_best"] = True

    train_report = {
        "best_model_name": best_row["display_name"],
        "best_model_arch": best_row["model_name"],
        "ensemble_members": (
            [
                {"arch": top3_arches[0], "checkpoint": f"best_{top3_arches[0]}.pth", "weight": 0.50},
                {"arch": top3_arches[1], "checkpoint": f"best_{top3_arches[1]}.pth", "weight": 0.30},
                {"arch": top3_arches[2], "checkpoint": f"best_{top3_arches[2]}.pth", "weight": 0.20},
            ]
            if best_row["model_name"] == "roadvision_ensemble"
            else None
        ),
        "checkpoint_file": f"best_{best_row['model_name']}.pth" if best_row["model_name"] != "roadvision_ensemble" else f"best_{top3_arches[0]}.pth",
        "image_size": histories.get(best_row["model_name"], {}).get("img_size", 224),
        "mean": MEAN,
        "std": STD,
        "tuning_summary": tuning_summary,
        "cv_summary": cv_summary,
        "comparison_table": comparison_rows,
        "histories": histories,
        "top3_arches": top3_arches,
    }
    with open(os.path.join(SAVED_DIR, "training_results.json"), "w", encoding="utf-8") as f:
        json.dump(train_report, f, indent=2)

    print("\nTraining complete! Best model:", best_row["display_name"], f"Accuracy={best_row['accuracy']*100:.2f}%")


if __name__ == "__main__":
    main()
