"""Model loading, inference, Grad-CAM explainability, and metrics service."""
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# Ensure backend/ is importable
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from ml.models import build_model, compute_dape_descriptor  # noqa: E402
from app.utils.image_utils import encode_rgb_to_base64  # noqa: E402
from app.utils.priority import compute_maintenance_priority  # noqa: E402


class ModelService:
    """Singleton service that loads trained road damage model(s) once at startup."""

    def __init__(self, model_dir: str, eval_dir: str):
        self.model_dir = model_dir
        self.eval_dir = eval_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.loaded = False
        self.load_error: Optional[str] = None
        self.metadata: Dict[str, Any] = {}
        self.class_names: List[str] = []
        self.models: List[Dict[str, Any]] = []
        self.primary_model = None
        self.primary_model_name = ""
        self.image_size = 224
        self.transform = None
        self._load_models()

    def _load_models(self) -> None:
        meta_path = os.path.join(self.model_dir, "model_metadata.json")
        if not os.path.exists(meta_path):
            self.load_error = f"Model metadata not found at {meta_path}. Run training first."
            return

        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

            self.class_names = self.metadata["class_names"]
            self.image_size = int(self.metadata.get("image_size", 224))
            mean = self.metadata.get("mean", [0.485, 0.456, 0.406])
            std = self.metadata.get("std", [0.229, 0.224, 0.225])
            self.transform = transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])

            ensemble_spec = self.metadata.get("ensemble_members")
            if ensemble_spec:
                available_members = [
                    m for m in ensemble_spec
                    if os.path.exists(os.path.join(self.model_dir, m["checkpoint"]))
                ]
                if not available_members:
                    raise FileNotFoundError(f"No model checkpoints found in {self.model_dir}")
                for member in available_members:
                    ckpt_path = os.path.join(self.model_dir, member["checkpoint"])
                    net = build_model(member["arch"], num_classes=len(self.class_names), pretrained=False)
                    state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
                    net.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
                    net.to(self.device).eval()
                    self.models.append({"name": member["arch"], "weight": float(member["weight"]), "net": net})
                self.primary_model = self.models[0]["net"]
                if len(self.models) == len(ensemble_spec):
                    self.primary_model_name = self.metadata.get("best_model_name", "RoadVision-Ensemble")
                else:
                    self.primary_model_name = f"DenseNet121 + Spatial Attention ({self.models[0]['name']})"
            else:
                ckpt_file = self.metadata.get("checkpoint_file", "best_model.pth")
                arch = self.metadata.get("best_model_arch", "roadvision_plus")
                ckpt_path = os.path.join(self.model_dir, ckpt_file)
                net = build_model(arch, num_classes=len(self.class_names), pretrained=False)
                state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
                net.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
                net.to(self.device).eval()
                self.models.append({"name": arch, "weight": 1.0, "net": net})
                self.primary_model = net
                self.primary_model_name = self.metadata.get("best_model_name", arch)

            self.loaded = True
            self.load_error = None
        except Exception as exc:
            self.loaded = False
            self.load_error = str(exc)

    def _compute_gradcam(self, input_tensor: torch.Tensor, target_idx: int, rgb_resized: np.ndarray) -> tuple:
        """Compute Grad-CAM heatmap overlay and estimated defect coverage ratio."""
        net = self.primary_model
        target_layer = None
        if hasattr(net, "cbam") and hasattr(net, "dysnake"):
            target_layer = net.cbam
        elif hasattr(net, "cbam"):
            target_layer = net.cbam
        elif hasattr(net, "layer4"):
            target_layer = net.layer4

        if target_layer is None:
            # Gradient saliency fallback for ViT
            inp = input_tensor.clone().detach().requires_grad_(True)
            logits = net(inp)
            score = logits[0, target_idx]
            net.zero_grad()
            score.backward()
            cam = inp.grad.abs().squeeze(0).mean(dim=0).cpu().numpy()
        else:
            activations = []
            gradients = []

            def fwd_hook(_m, _i, out):
                activations.append(out.detach())

            def bwd_hook(_m, _gi, go):
                gradients.append(go[0].detach())

            h1 = target_layer.register_forward_hook(fwd_hook)
            h2 = target_layer.register_full_backward_hook(bwd_hook)
            try:
                net.zero_grad()
                logits = net(input_tensor)
                score = logits[0, target_idx]
                score.backward()
                act = activations[0][0]
                grad = gradients[0][0]
                weights = grad.mean(dim=(1, 2), keepdim=True)
                cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
            finally:
                h1.remove()
                h2.remove()

        cam = cv2.resize(cam, (rgb_resized.shape[1], rgb_resized.shape[0]))
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam)

        damage_extent_ratio = float((cam_norm > 0.45).mean())
        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_norm), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay = np.uint8(0.58 * rgb_resized + 0.42 * heatmap_rgb)
        return encode_rgb_to_base64(overlay, fmt="PNG"), round(damage_extent_ratio, 4)

    @staticmethod
    def _iou(box_a: List[int], box_b: List[int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1, (bx2 - bx1) * (by2 - by1))
        return inter / float(area_a + area_b - inter)

    def _propose_defect_regions(self, rgb: np.ndarray) -> List[List[int]]:
        """Propose high-precision candidate bounding boxes for road defects while rejecting sky, foliage, and lane markings."""
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        # Road plane typically occupies lower 70% in street/dashcam photos
        y_start = int(h * 0.30) if h >= 240 else 0
        roi_gray = gray[y_start:, :]
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(roi_gray)

        # 1. Dark cavity / dry pothole detector (morphological black-hat)
        k_size = max(17, int(min(h, w) * 0.065) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        blackhat = cv2.morphologyEx(clahe, cv2.MORPH_BLACKHAT, kernel)
        _, dark_mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 2. Waterlogged puddle reflection detector (bright, low-saturation regions on road, excluding white lane paint)
        roi_sat = hsv[y_start:, :, 1]
        roi_val = hsv[y_start:, :, 2]
        puddle_mask = ((roi_val > 145) & (roi_val < 238) & (roi_sat < 60)).astype(np.uint8) * 255

        # 3. High-gradient crack/spalling mask (strict threshold to ignore normal asphalt grain)
        gx = cv2.Sobel(clahe, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(clahe, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        grad_u8 = np.clip(grad / (grad.max() + 1e-6) * 255.0, 0, 255).astype(np.uint8)
        _, edge_mask = cv2.threshold(grad_u8, 68, 255, cv2.THRESH_BINARY)

        min_w = max(28, int(w * 0.055))
        min_h = max(20, int(h * 0.04))
        max_area = w * h * 0.28
        raw_boxes: List[List[int]] = []

        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        for mask in (dark_mask, puddle_mask, edge_mask):
            cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                area = bw * bh
                if bw < min_w or bh < min_h or area > max_area:
                    continue
                if bw / max(1, bh) > 6.5 or bh / max(1, bw) > 6.5:
                    continue
                x1 = max(0, x)
                y1 = max(0, y + y_start)
                x2 = min(w, x + bw)
                y2 = min(h, y + y_start + bh)

                patch_gray = gray[y1:y2, x1:x2]
                if patch_gray.size == 0 or float(patch_gray.std()) < 16.0:
                    continue

                # Reject vegetation (green-dominant) or blue sky patches
                patch_rgb = rgb[y1:y2, x1:x2]
                mr, mg, mb = float(patch_rgb[:, :, 0].mean()), float(patch_rgb[:, :, 1].mean()), float(patch_rgb[:, :, 2].mean())
                if mg > mr + 10.0 and mg > mb + 10.0:
                    continue
                if mb > mr + 18.0 and float(patch_gray.mean()) > 135.0:
                    continue

                raw_boxes.append([x1, y1, x2, y2])

        deduped: List[List[int]] = []
        for b in sorted(raw_boxes, key=lambda bx: (bx[2] - bx[0]) * (bx[3] - bx[1]), reverse=True):
            if all(self._iou(b, kept) < 0.55 for kept in deduped):
                deduped.append(b)
            if len(deduped) >= 36:
                break
        return deduped

    def detect_all_defects(self, pil_img: Image.Image, conf_threshold: float = 0.72) -> Dict[str, Any]:
        """Detect and classify every pothole/crack defect in a full road image using
        multi-cue region proposals + batched PyTorch classification + margin filtering + NMS.
        """
        rgb = np.array(pil_img, dtype=np.uint8)
        h, w = rgb.shape[:2]
        proposals = self._propose_defect_regions(rgb)

        detections: List[Dict[str, Any]] = []
        if proposals:
            tensors = []
            padded_boxes = []
            for x1, y1, x2, y2 in proposals:
                bw, bh = x2 - x1, y2 - y1
                px, py = int(max(10, bw * 0.20)), int(max(10, bh * 0.20))
                cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
                cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
                crop_pil = Image.fromarray(rgb[cy1:cy2, cx1:cx2])
                tensors.append(self.transform(crop_pil))
                padded_boxes.append([x1, y1, x2, y2])

            batch = torch.stack(tensors, dim=0).to(self.device)
            probs_accum = np.zeros((len(proposals), len(self.class_names)), dtype=np.float64)
            total_w = 0.0
            with torch.no_grad():
                for member in self.models:
                    logits = member["net"](batch)
                    probs = F.softmax(logits, dim=-1).cpu().numpy()
                    probs_accum += member["weight"] * probs
                    total_w += member["weight"]
            probs_final = probs_accum / max(total_w, 1e-8)

            candidates = []
            for box, prob_vec in zip(padded_boxes, probs_final):
                sorted_probs = np.sort(prob_vec)[::-1]
                cls_idx = int(np.argmax(prob_vec))
                conf = float(sorted_probs[0])
                margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else conf
                lbl = self.class_names[cls_idx]

                # Stricter threshold for surface_damage/crack to avoid false positives on normal asphalt
                min_req = 0.78 if lbl in ("surface_damage", "crack") else conf_threshold
                if conf >= min_req and margin >= 0.25:
                    candidates.append({
                        "bbox": box,
                        "label": lbl,
                        "confidence": round(conf, 4),
                    })

            # Class-agnostic NMS (IoU > 0.30) and cap at 8 cleanest detections
            candidates.sort(key=lambda d: d["confidence"], reverse=True)
            kept: List[Dict[str, Any]] = []
            for cand in candidates:
                if all(self._iou(cand["bbox"], k["bbox"]) < 0.30 for k in kept):
                    kept.append(cand)
                if len(kept) >= 8:
                    break
            detections = kept

        # Draw bounding boxes on a copy of the original image
        annotated = rgb.copy()
        color_map = {
            "waterlogged_pothole": (239, 68, 68),   # red
            "pothole": (245, 158, 11),              # amber
            "surface_damage": (168, 85, 247),       # purple
            "crack": (56, 189, 248),                # cyan
        }
        thickness = max(2, int(min(h, w) / 220))
        font_scale = max(0.45, min(0.85, min(h, w) / 700.0))

        class_counts: Dict[str, int] = {}
        for idx, det in enumerate(detections, 1):
            x1, y1, x2, y2 = det["bbox"]
            lbl = det["label"]
            det["id"] = idx
            det["area_ratio"] = round(((x2 - x1) * (y2 - y1)) / float(max(1, h * w)), 4)
            class_counts[lbl] = class_counts.get(lbl, 0) + 1

            color = color_map.get(lbl, (56, 189, 248))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            tag = f"#{idx} {lbl.replace('_', ' ')} {det['confidence']*100:.0f}%"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
            ty1 = max(0, y1 - th - 8)
            cv2.rectangle(annotated, (x1, ty1), (x1 + tw + 8, ty1 + th + 8), color, -1)
            cv2.putText(
                annotated,
                tag,
                (x1 + 4, ty1 + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (10, 15, 28),
                2,
                cv2.LINE_AA,
            )

        return {
            "total_detections": len(detections),
            "class_counts": class_counts,
            "detections": detections,
            "detections_overlay": encode_rgb_to_base64(annotated, fmt="PNG"),
        }

    def predict(self, pil_img: Image.Image) -> Dict[str, Any]:
        """Run inference + Grad-CAM + DaPE orientation analysis + priority scoring."""
        if not self.loaded:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        t0 = time.perf_counter()
        rgb_resized = np.array(pil_img.resize((self.image_size, self.image_size)), dtype=np.uint8)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        probs_accum = np.zeros(len(self.class_names), dtype=np.float64)
        total_w = 0.0
        with torch.no_grad():
            for member in self.models:
                logits = member["net"](tensor)
                probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                probs_accum += member["weight"] * probs
                total_w += member["weight"]
        probs_final = probs_accum / max(total_w, 1e-8)

        pred_idx = int(np.argmax(probs_final))
        pred_class = self.class_names[pred_idx]
        confidence = float(probs_final[pred_idx])

        gradcam_b64, extent_ratio = self._compute_gradcam(tensor, pred_idx, rgb_resized)
        multi_det = self.detect_all_defects(pil_img)
        if multi_det["total_detections"] > 0:
            total_det_area = sum(d["area_ratio"] for d in multi_det["detections"])
            extent_ratio = round(max(extent_ratio, min(0.85, total_det_area)), 4)

        dape_vec = compute_dape_descriptor(rgb_resized, grid_size=4)
        # Summarize dominant orientation & edge intensity from 4x4 grid
        cos_vals = dape_vec[2::5]
        sin_vals = dape_vec[3::5]
        mag_vals = dape_vec[4::5]
        mean_angle_deg = float(np.degrees(0.5 * np.arctan2(np.mean(sin_vals), np.mean(cos_vals))))
        edge_density = float(np.mean(mag_vals))

        priority = compute_maintenance_priority(pred_class, confidence, extent_ratio)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        sorted_pairs = sorted(
            [(cls_name, float(p)) for cls_name, p in zip(self.class_names, probs_final)],
            key=lambda x: x[1],
            reverse=True,
        )

        return {
            "model_name": self.primary_model_name,
            "predicted_class": pred_class,
            "confidence": round(confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in sorted_pairs},
            "top_predictions": [{"label": k, "probability": round(v, 4)} for k, v in sorted_pairs],
            "total_detections": multi_det["total_detections"],
            "class_counts": multi_det["class_counts"],
            "detections": multi_det["detections"],
            "detections_overlay": multi_det["detections_overlay"],
            "priority": priority,
            "explainability": {
                "gradcam_overlay": gradcam_b64,
                "damage_extent_ratio": extent_ratio,
                "dape_dominant_angle_deg": round(mean_angle_deg, 2),
                "dape_edge_density": round(edge_density, 4),
            },
            "inference_time_ms": elapsed_ms,
        }

    def get_metrics(self) -> Dict[str, Any]:
        """Return saved training, validation, and test evaluation metrics."""
        if not self.metadata:
            return {"loaded": False, "error": self.load_error or "No metadata available."}
        return {
            "loaded": self.loaded,
            "best_model_name": self.primary_model_name,
            "dataset_summary": self.metadata.get("dataset_summary", {}),
            "class_names": self.class_names,
            "test_metrics": self.metadata.get("test_metrics", {}),
            "model_comparison": self.metadata.get("model_comparison", []),
            "confusion_matrix": self.metadata.get("confusion_matrix", []),
            "classification_report": self.metadata.get("classification_report", {}),
            "training_history": self.metadata.get("training_history", {}),
            "overfitting_check": self.metadata.get("overfitting_check", {}),
            "dape_feature_importance": self.metadata.get("dape_feature_importance", []),
            "plots": self.metadata.get("plots", []),
        }
