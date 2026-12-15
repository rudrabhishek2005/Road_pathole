"""Task 4: Comprehensive Evaluation, Overfitting Audit, ROC Curves,
Grad-CAM Visual Explanations, and SHAP DaPE Feature Importance.
"""
import json
import os
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import auc, classification_report, confusion_matrix, roc_curve
from sklearn.preprocessing import label_binarize
import shap
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import build_model, compute_dape_descriptor
from train import MEAN, STD, RoadCropDataset, compute_metrics_dict, evaluate_loader, make_transforms

ML_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(ML_DIR, "data", "processed")
SAVED_DIR = os.path.join(ML_DIR, "saved_models")
EVAL_DIR = os.path.join(ML_DIR, "evaluation_outputs")
os.makedirs(EVAL_DIR, exist_ok=True)


def plot_confusion_matrix(cm: np.ndarray, class_names: list, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=[c.replace("_", "\n") for c in class_names],
        yticklabels=[c.replace("_", " ") for c in class_names],
        title="Test Set Confusion Matrix (Best Model)",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_roc_curves(y_true: np.ndarray, probs: np.ndarray, class_names: list, out_path: str) -> None:
    n_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y_true, probs[:, 1])
        ax.plot(fpr, tpr, lw=2.2, label=f"{class_names[1]} (AUC = {auc(fpr, tpr):.3f})")
    else:
        y_bin = label_binarize(y_true, classes=list(range(n_classes)))
        for i, cname in enumerate(class_names):
            if y_bin[:, i].sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
            ax.plot(fpr, tpr, lw=2.0, label=f"{cname.replace('_', ' ')} (AUC = {auc(fpr, tpr):.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Multi-Class ROC Curves (One-vs-Rest)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_training_curves(histories: dict, target_arch: str, out_path: str) -> None:
    h_info = histories.get(target_arch) or next(iter(histories.values()))
    hist = h_info["history"]
    epochs = range(1, len(hist["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(epochs, hist["train_loss"], "o-", label="Train Loss", color="#38bdf8")
    axes[0].plot(epochs, hist["val_loss"], "s-", label="Validation Loss", color="#f59e0b")
    axes[0].set_title(f"{h_info['display_name']} — Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [a * 100 for a in hist["train_acc"]], "o-", label="Train Accuracy (%)", color="#22c55e")
    axes[1].plot(epochs, [a * 100 for a in hist["val_acc"]], "s-", label="Validation Accuracy (%)", color="#a78bfa")
    axes[1].set_title(f"{h_info['display_name']} — Accuracy Curve", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_model_comparison(comparison_rows: list, out_path: str) -> None:
    names = [r["display_name"].split(" (")[0] for r in comparison_rows]
    accs = [r["accuracy"] * 100 for r in comparison_rows]
    f1s = [r["f1_macro"] * 100 for r in comparison_rows]

    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(12, 5.5))
    b1 = ax.bar(x - w / 2, accs, width=w, label="Test Accuracy (%)", color="#38bdf8")
    b2 = ax.bar(x + w / 2, f1s, width=w, label="Macro F1 (%)", color="#22c55e")
    ax.axhline(90.0, color="#ef4444", linestyle="--", linewidth=1.4, label="90% Target Threshold")
    ax.axhline(78.6, color="#f59e0b", linestyle=":", linewidth=1.4, label="RoadCLIP Paper (78.6%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Benchmark Comparison on Held-Out Test Split", fontweight="bold")
    ax.legend(loc="lower right")
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.1f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def generate_gradcam_grid(model, test_df: pd.DataFrame, class_names: list, img_size: int, device: torch.device, out_path: str) -> None:
    _, eval_tf = make_transforms(img_size)
    model.eval()

    target_layer = getattr(model, "cbam", None) or getattr(model, "layer4", None)
    samples = []
    for cls_idx, cname in enumerate(class_names):
        sub = test_df[test_df["label_idx"] == cls_idx]
        if len(sub) > 0:
            samples.append(sub.iloc[0])

    samples = samples[:6]
    fig, axes = plt.subplots(len(samples), 3, figsize=(10.5, 3.0 * len(samples)))
    if len(samples) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, row in enumerate(samples):
        img_path = os.path.join(ML_DIR, row["image_path"])
        pil = Image.open(img_path).convert("RGB").resize((img_size, img_size))
        rgb = np.array(pil, dtype=np.uint8)
        inp = eval_tf(pil).unsqueeze(0).to(device)

        acts, grads = [], []
        if target_layer is not None:
            h1 = target_layer.register_forward_hook(lambda _m, _i, o: acts.append(o.detach()))
            h2 = target_layer.register_full_backward_hook(lambda _m, _gi, go: grads.append(go[0].detach()))
            logits = model(inp)
            pred_idx = int(logits.argmax(dim=1).item())
            conf = float(F.softmax(logits, dim=-1)[0, pred_idx].item())
            model.zero_grad()
            logits[0, pred_idx].backward()
            h1.remove()
            h2.remove()
            weights = grads[0][0].mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * acts[0][0]).sum(dim=0)).cpu().numpy()
        else:
            inp_g = inp.clone().detach().requires_grad_(True)
            logits = model(inp_g)
            pred_idx = int(logits.argmax(dim=1).item())
            conf = float(F.softmax(logits, dim=-1)[0, pred_idx].item())
            model.zero_grad()
            logits[0, pred_idx].backward()
            cam = inp_g.grad.abs().squeeze(0).mean(dim=0).cpu().numpy()

        cam = cv2.resize(cam, (img_size, img_size))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        hm_rgb = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = np.uint8(0.58 * rgb + 0.42 * hm_rgb)

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(f"True: {row['label']}", fontsize=9, fontweight="bold")
        axes[row_idx, 1].imshow(hm_rgb)
        axes[row_idx, 1].set_title("Grad-CAM Saliency", fontsize=9)
        axes[row_idx, 2].imshow(overlay)
        axes[row_idx, 2].set_title(f"Pred: {class_names[pred_idx]} ({conf*100:.1f}%)", fontsize=9, fontweight="bold")
        for c in range(3):
            axes[row_idx, c].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def compute_dape_shap_explainability(df: pd.DataFrame, class_names: list, out_path: str) -> list:
    """Compute interpretable domain features (DaPE Sobel orientation + texture + color stats)
    and run SHAP TreeExplainer to explain what geometric cues separate road damage types.
    """
    sample_df = df.sample(n=min(500, len(df)), random_state=42).reset_index(drop=True)
    feats = []
    for _, r in sample_df.iterrows():
        img = np.array(Image.open(os.path.join(ML_DIR, r["image_path"])).convert("RGB").resize((128, 128)))
        dape = compute_dape_descriptor(img, grid_size=2)  # 4 cells * 5 = 20 features
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        row_vec = [
            float(np.mean(dape[2::5])),   # mean cos(theta)
            float(np.mean(dape[3::5])),   # mean sin(theta)
            float(np.mean(dape[4::5])),   # mean Sobel edge density
            float(np.std(dape[4::5])),    # spatial edge heterogeneity
            float(r["aspect_ratio"]),
            float(r["brightness"]),
            float(r["contrast"]),
            lap_var,
            float(img[:, :, 0].mean()),
            float(img[:, :, 2].mean()),
        ]
        feats.append(row_vec)

    feat_names = [
        "DaPE_cos_theta",
        "DaPE_sin_theta",
        "DaPE_edge_density",
        "DaPE_spatial_spread",
        "Crop_aspect_ratio",
        "Surface_brightness",
        "Surface_contrast",
        "Texture_Laplacian_var",
        "Mean_Red_channel",
        "Mean_Blue_channel",
    ]
    X = np.array(feats, dtype=np.float32)
    y = sample_df["label_idx"].astype(int).values

    rf = RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42)
    rf.fit(X, y)

    explainer = shap.TreeExplainer(rf)
    shap_vals = explainer.shap_values(X)
    # Handle both list-of-arrays and 3D ndarray across SHAP versions
    if isinstance(shap_vals, list):
        mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
    else:
        arr = np.abs(shap_vals)
        mean_abs = arr.mean(axis=(0, 2)) if arr.ndim == 3 else arr.mean(axis=0)

    order = np.argsort(mean_abs)[::-1]
    sorted_names = [feat_names[i] for i in order]
    sorted_vals = [float(mean_abs[i]) for i in order]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(sorted_names[::-1], sorted_vals[::-1], color="#38bdf8")
    ax.set_title("SHAP Mean |Impact| of DaPE Geometric & Pavement Features", fontweight="bold")
    ax.set_xlabel("Mean |SHAP value| across road damage classes")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

    return [{"feature": n, "mean_abs_shap": round(v, 5)} for n, v in zip(sorted_names, sorted_vals)]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(os.path.join(PROC_DIR, "splits.csv"))
    with open(os.path.join(PROC_DIR, "dataset_summary.json"), "r", encoding="utf-8") as f:
        ds_summary = json.load(f)
    with open(os.path.join(SAVED_DIR, "training_results.json"), "r", encoding="utf-8") as f:
        train_res = json.load(f)

    class_names = ds_summary["class_names"]
    num_classes = len(class_names)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    img_size = int(train_res.get("image_size", 224))
    _, eval_tf = make_transforms(img_size)
    test_loader = DataLoader(RoadCropDataset(test_df, eval_tf), batch_size=32, shuffle=False)

    ensemble_members = train_res.get("ensemble_members")
    y_true = None
    if ensemble_members:
        probs_accum = None
        total_w = 0.0
        primary_model = None
        for idx, m in enumerate(ensemble_members):
            net = build_model(m["arch"], num_classes=num_classes, pretrained=False).to(device)
            state = torch.load(os.path.join(SAVED_DIR, m["checkpoint"]), map_location=device, weights_only=True)
            net.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
            _, probs, y_true = evaluate_loader(net, test_loader, device, tta=True)
            probs_accum = probs * m["weight"] if probs_accum is None else probs_accum + probs * m["weight"]
            total_w += m["weight"]
            if idx == 0:
                primary_model = net
        test_probs = probs_accum / total_w
    else:
        arch = train_res["best_model_arch"]
        net = build_model(arch, num_classes=num_classes, pretrained=False).to(device)
        state = torch.load(os.path.join(SAVED_DIR, train_res["checkpoint_file"]), map_location=device, weights_only=True)
        net.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        _, test_probs, y_true = evaluate_loader(net, test_loader, device, tta=True)
        primary_model = net

    y_pred = np.argmax(test_probs, axis=1)
    test_metrics = compute_metrics_dict(y_true, test_probs)
    cm = confusion_matrix(y_true, y_pred).tolist()
    cls_report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)

    # Generate all required plots
    plot_confusion_matrix(np.array(cm), class_names, os.path.join(EVAL_DIR, "confusion_matrix.png"))
    plot_roc_curves(y_true, test_probs, class_names, os.path.join(EVAL_DIR, "roc_curves.png"))
    curve_arch = train_res["top3_arches"][0] if train_res["best_model_arch"] == "roadvision_ensemble" else train_res["best_model_arch"]
    plot_training_curves(train_res["histories"], curve_arch, os.path.join(EVAL_DIR, "training_curves.png"))
    plot_model_comparison(train_res["comparison_table"], os.path.join(EVAL_DIR, "model_comparison.png"))
    generate_gradcam_grid(primary_model, test_df, class_names, img_size, device, os.path.join(EVAL_DIR, "gradcam_explainability.png"))
    shap_importance = compute_dape_shap_explainability(df, class_names, os.path.join(EVAL_DIR, "feature_importance_shap.png"))

    # Honest overfitting audit
    best_row = next(r for r in train_res["comparison_table"] if r["is_best"])
    tr_acc = float(best_row["train_accuracy"])
    va_acc = float(best_row["val_accuracy"])
    te_acc = float(test_metrics["accuracy"])
    gap = round(tr_acc - te_acc, 4)
    if gap <= 0.05:
        status = "Healthy"
        verdict = f"Generalization is strong: Train-Test gap is only {gap*100:.2f}% (Train {tr_acc*100:.2f}%, Val {va_acc*100:.2f}%, Test {te_acc*100:.2f}%)."
    elif gap <= 0.10:
        status = "Mild Overfitting"
        verdict = f"Mild overfitting observed (Train-Test gap {gap*100:.2f}%), mitigated by weight decay, dropout, label smoothing, and early stopping."
    else:
        status = "Overfitting Notice"
        verdict = f"Noticeable Train-Test gap ({gap*100:.2f}%); consider expanding training samples or stronger regularization."

    plots = [
        {"filename": "model_comparison.png", "title": "Model Comparison vs. 90% Target & Base Paper"},
        {"filename": "training_curves.png", "title": "Training vs. Validation Loss & Accuracy Curves"},
        {"filename": "confusion_matrix.png", "title": "Test Confusion Matrix"},
        {"filename": "roc_curves.png", "title": "Multi-Class ROC Curves (OvR)"},
        {"filename": "gradcam_explainability.png", "title": "Grad-CAM Visual Explainability"},
        {"filename": "feature_importance_shap.png", "title": "SHAP DaPE Geometric & Texture Importance"},
        {"filename": "eda_class_distribution.png", "title": "EDA: Class Distribution & Stratified Splits"},
        {"filename": "eda_image_properties.png", "title": "EDA: Aspect Ratio, Brightness & Edge Density"},
    ]

    metadata = {
        "best_model_name": train_res["best_model_name"],
        "best_model_arch": train_res["best_model_arch"],
        "checkpoint_file": train_res["checkpoint_file"],
        "ensemble_members": ensemble_members,
        "image_size": img_size,
        "mean": MEAN,
        "std": STD,
        "class_names": class_names,
        "dataset_summary": ds_summary,
        "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
        "confusion_matrix": cm,
        "classification_report": cls_report,
        "model_comparison": train_res["comparison_table"],
        "tuning_summary": train_res["tuning_summary"],
        "cv_summary": train_res["cv_summary"],
        "training_history": train_res["histories"].get(curve_arch, {}).get("history", {}),
        "overfitting_check": {
            "status": status,
            "train_accuracy": round(tr_acc, 4),
            "val_accuracy": round(va_acc, 4),
            "test_accuracy": round(te_acc, 4),
            "train_test_gap": gap,
            "verdict": verdict,
        },
        "dape_feature_importance": shap_importance,
        "plots": plots,
    }

    with open(os.path.join(SAVED_DIR, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Evaluation complete! Saved model_metadata.json and all plots.")
    print(f"Final Test Accuracy: {te_acc*100:.2f}% | Macro F1: {test_metrics['f1_macro']*100:.2f}% | ROC-AUC: {test_metrics['roc_auc_ovr']*100:.2f}%")


if __name__ == "__main__":
    main()
