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
