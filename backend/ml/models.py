"""Neural architectures for Road Damage Understanding:
1. RoadCLIPDaPEBaseline (Base paper ViT + DaPE orientation prior + prototype cosine head)
2. ResNet50CBAM (ResNet-50 + Convolutional Block Attention Module)
3. DenseNet121BRA (DenseNet-121 + Spatial-Channel Attention)
4. MultiScaleDySnakeNet (ResNet/ConvNeXt multi-scale BiFPN-style + directional 1x7 / 7x1 DySnake kernels)
5. RoadVisionPlus (Proposed: Multi-Scale + CBAM + DySnake + DaPE Orientation MLP + Concept Prototype Fusion)
"""
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ---------------------------------------------------------------------------
# DaPE: Disease-aware Positional & Orientation Feature Extractor (Base Paper)
# ---------------------------------------------------------------------------
def compute_dape_descriptor(rgb_np: np.ndarray, grid_size: int = 4) -> np.ndarray:
    """Compute grid-wise DaPE spatial-orientation descriptor [x, y, cos(theta), sin(theta), mag].
    Returns a 1D float32 feature vector of length grid_size * grid_size * 5 (= 80 for 4x4).
    """
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    # Structure tensor orientation (doubled angle for 180-deg crack symmetry)
    jxx = gx * gx
    jyy = gy * gy
    jxy = gx * gy
    mag = np.sqrt(jxx + jyy) + 1e-6

    h, w = gray.shape
    feats: List[float] = []
    for r in range(grid_size):
        y0, y1 = int(r * h / grid_size), int((r + 1) * h / grid_size)
        for c in range(grid_size):
            x0, x1 = int(c * w / grid_size), int((c + 1) * w / grid_size)
            sxx = float(jxx[y0:y1, x0:x1].mean())
            syy = float(jyy[y0:y1, x0:x1].mean())
            sxy = float(jxy[y0:y1, x0:x1].mean())
            theta = 0.5 * np.arctan2(2.0 * sxy, sxx - syy + 1e-8)
            nx = (c + 0.5) / grid_size
            ny = (r + 0.5) / grid_size
            edge_density = float(mag[y0:y1, x0:x1].mean())
            feats.extend([nx, ny, float(np.cos(theta)), float(np.sin(theta)), min(1.0, edge_density * 4.0)])
    return np.array(feats, dtype=np.float32)


def compute_dape_batch(images_tensor: torch.Tensor, grid_size: int = 4) -> torch.Tensor:
    """Fast GPU/PyTorch Sobel structure-tensor DaPE descriptor for a batch (B, 3, H, W)."""
    device = images_tensor.device
    # Convert normalized or [0,1] tensor to luminance
    gray = 0.299 * images_tensor[:, 0:1] + 0.587 * images_tensor[:, 1:2] + 0.114 * images_tensor[:, 2:3]
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)

    jxx = F.adaptive_avg_pool2d(gx * gx, (grid_size, grid_size))
    jyy = F.adaptive_avg_pool2d(gy * gy, (grid_size, grid_size))
    jxy = F.adaptive_avg_pool2d(gx * gy, (grid_size, grid_size))
    mag = F.adaptive_avg_pool2d(torch.sqrt(gx * gx + gy * gy + 1e-6), (grid_size, grid_size))

    theta = 0.5 * torch.atan2(2.0 * jxy, jxx - jyy + 1e-6)
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)

    ys = torch.linspace(0.5 / grid_size, 1.0 - 0.5 / grid_size, grid_size, device=device)
    xs = torch.linspace(0.5 / grid_size, 1.0 - 0.5 / grid_size, grid_size, device=device)
    gy_coord, gx_coord = torch.meshgrid(ys, xs, indexing="ij")
    bsz = images_tensor.size(0)
    gx_b = gx_coord.unsqueeze(0).unsqueeze(0).expand(bsz, 1, grid_size, grid_size)
    gy_b = gy_coord.unsqueeze(0).unsqueeze(0).expand(bsz, 1, grid_size, grid_size)

    # (B, 5, grid, grid) -> (B, 5*grid*grid)
    stacked = torch.cat([gx_b, gy_b, cos_t, sin_t, torch.clamp(mag, 0.0, 2.0)], dim=1)
    return stacked.flatten(1)


# ---------------------------------------------------------------------------
# Attention & Crack-Topology Modules (CBAM, DySnake-Strip, BiFPN-style)
# ---------------------------------------------------------------------------
class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial Attention)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(8, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg_p = F.adaptive_avg_pool2d(x, 1).view(b, c)
        max_p = F.adaptive_max_pool2d(x, 1).view(b, c)
        ch_att = torch.sigmoid(self.mlp(avg_p) + self.mlp(max_p)).view(b, c, 1, 1)
        x = x * ch_att
        sp_avg = x.mean(dim=1, keepdim=True)
        sp_max, _ = x.max(dim=1, keepdim=True)
        sp_att = self.spatial(torch.cat([sp_avg, sp_max], dim=1))
        return x * sp_att


class DySnakeStripBlock(nn.Module):
    """Anisotropic multi-directional strip convolutions (1x7, 7x1, 3x3) for elongated crack capture."""

    def __init__(self, channels: int):
        super().__init__()
        branch_c = channels // 4
        self.proj_in = nn.Sequential(
            nn.Conv2d(channels, branch_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_c),
            nn.GELU(),
        )
        self.h_conv = nn.Conv2d(branch_c, branch_c, kernel_size=(1, 7), padding=(0, 3), groups=branch_c, bias=False)
        self.v_conv = nn.Conv2d(branch_c, branch_c, kernel_size=(7, 1), padding=(3, 0), groups=branch_c, bias=False)
        self.d_conv = nn.Conv2d(branch_c, branch_c, kernel_size=3, padding=2, dilation=2, groups=branch_c, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_c * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj_in(x)
        out = torch.cat([self.h_conv(z), self.v_conv(z), self.d_conv(z)], dim=1)
        return x + self.fuse(out)


class BiFPNFusion(nn.Module):
    """Weighted bidirectional multi-scale feature fusion (inspired by BiFPN)."""

    def __init__(self, in_channels_list: List[int], out_dim: int = 256):
        super().__init__()
        self.projs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, out_dim, kernel_size=1, bias=False), nn.BatchNorm2d(out_dim), nn.GELU())
            for c in in_channels_list
        ])
        self.weights = nn.Parameter(torch.ones(len(in_channels_list), dtype=torch.float32))
        self.refine = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        w = F.relu(self.weights)
        w = w / (w.sum() + 1e-6)
        target_hw = feats[-1].shape[-2:]
        fused = 0.0
        for idx, (proj, feat) in enumerate(zip(self.projs, feats)):
            p = proj(feat)
            if p.shape[-2:] != target_hw:
                p = F.adaptive_avg_pool2d(p, target_hw)
            fused = fused + w[idx] * p
        return self.refine(fused)


# ---------------------------------------------------------------------------
# Model Definitions
# ---------------------------------------------------------------------------
class RoadCLIPDaPEBaseline(nn.Module):
    """Base Paper Baseline: ViT-B/16 Vision Encoder + DaPE Spatial MLP + Learnable Concept Prototypes."""

    def __init__(self, num_classes: int, pretrained: bool = True, dape_grid: int = 4, emb_dim: int = 256):
        super().__init__()
        weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        self.vit = models.vit_b_16(weights=weights)
        in_dim = self.vit.heads.head.in_features
        self.vit.heads.head = nn.Identity()

        self.dape_grid = dape_grid
        dape_in = 5 * dape_grid * dape_grid
        self.dape_mlp = nn.Sequential(
            nn.Linear(dape_in, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, emb_dim),
        )
        self.vis_proj = nn.Sequential(
            nn.Linear(in_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )
        self.prototypes = nn.Parameter(torch.randn(num_classes, emb_dim) * 0.02)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(12.0), dtype=torch.float32))
        self.linear_head = nn.Linear(emb_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vis = self.vis_proj(self.vit(x))
        dape = self.dape_mlp(compute_dape_batch(x, self.dape_grid))
        joint = F.normalize(vis + 0.35 * dape, dim=-1)
        protos = F.normalize(self.prototypes, dim=-1)
        scale = torch.clamp(self.logit_scale.exp(), max=50.0)
        cos_logits = scale * (joint @ protos.t())
        return 0.7 * cos_logits + 0.3 * self.linear_head(vis + 0.35 * dape)


class ResNet50CBAM(nn.Module):
    """ResNet-50 backbone enhanced with CBAM spatial-channel attention."""

    def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.cbam = CBAMBlock(2048)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.cbam(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.forward_features(x)
        pooled = F.adaptive_avg_pool2d(feat_map, 1).flatten(1)
        return self.head(pooled)


class DenseNet121BRA(nn.Module):
    """DenseNet-121 with spatial-channel attention gating."""

    def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        backbone = models.densenet121(weights=weights)
        self.features = backbone.features
        self.cbam = CBAMBlock(1024)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(1024, 384),
            nn.BatchNorm1d(384),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(384, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = F.relu(self.features(x), inplace=True)
        f = self.cbam(f)
        pooled = F.adaptive_avg_pool2d(f, 1).flatten(1)
        return self.classifier(pooled)


class MultiScaleDySnakeNet(nn.Module):
    """Multi-scale BiFPN + DySnake-Strip convolutions over ResNet-50 stages 2, 3, 4."""

    def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.bifpn = BiFPNFusion([512, 1024, 2048], out_dim=384)
        self.dysnake = DySnakeStripBlock(384)
        self.cbam = CBAMBlock(384)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(384 * 2, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        fused = self.cbam(self.dysnake(self.bifpn([f2, f3, f4])))
        avg_p = F.adaptive_avg_pool2d(fused, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(fused, 1).flatten(1)
        return self.head(torch.cat([avg_p, max_p], dim=1))


class RoadVisionPlus(nn.Module):
    """Proposed Champion Model:
    Combines Multi-Scale BiFPN + DySnakeStrip + CBAM visual branch with
    DaPE Orientation MLP + Learnable Domain Concept Prototypes.
    """

    def __init__(self, num_classes: int, pretrained: bool = True, dape_grid: int = 4, dropout: float = 0.3):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.bifpn = BiFPNFusion([512, 1024, 2048], out_dim=384)
        self.dysnake = DySnakeStripBlock(384)
        self.cbam = CBAMBlock(384)

        self.dape_grid = dape_grid
        dape_in = 5 * dape_grid * dape_grid
        self.dape_mlp = nn.Sequential(
            nn.Linear(dape_in, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 128),
            nn.GELU(),
        )

        # Joint representation dimension = 384*2 (avg+max) + 128 (DaPE) = 896 -> 256
        self.joint_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(384 * 2 + 128, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
        )
        self.prototypes = nn.Parameter(torch.randn(num_classes, 256) * 0.02)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(14.0), dtype=torch.float32))
        self.classifier = nn.Linear(256, num_classes)

    def forward_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """Return final spatial feature map (used for Grad-CAM)."""
        z = self.stem(x)
        z = self.layer1(z)
        f2 = self.layer2(z)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return self.cbam(self.dysnake(self.bifpn([f2, f3, f4])))

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        fmap = self.forward_feature_map(x)
        avg_p = F.adaptive_avg_pool2d(fmap, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(fmap, 1).flatten(1)
        dape_vec = self.dape_mlp(compute_dape_batch(x, self.dape_grid))
        joint = self.joint_proj(torch.cat([avg_p, max_p, dape_vec], dim=1))

        # Hybrid prototype cosine + linear classification logits
        joint_norm = F.normalize(joint, dim=-1)
        proto_norm = F.normalize(self.prototypes, dim=-1)
        scale = torch.clamp(self.logit_scale.exp(), max=50.0)
        cos_logits = scale * (joint_norm @ proto_norm.t())
        logits = 0.5 * cos_logits + 0.5 * self.classifier(joint)
        if return_embedding:
            return logits, joint_norm, proto_norm
        return logits


def build_model(model_name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    registry = {
        "roadclip_dape_baseline": lambda: RoadCLIPDaPEBaseline(num_classes=num_classes, pretrained=pretrained),
        "resnet50_cbam": lambda: ResNet50CBAM(num_classes=num_classes, pretrained=pretrained, dropout=dropout),
        "densenet121_bra": lambda: DenseNet121BRA(num_classes=num_classes, pretrained=pretrained, dropout=dropout),
        "multiscale_dysnake": lambda: MultiScaleDySnakeNet(num_classes=num_classes, pretrained=pretrained, dropout=dropout),
        "roadvision_plus": lambda: RoadVisionPlus(num_classes=num_classes, pretrained=pretrained, dropout=dropout),
    }
    if model_name not in registry:
        raise ValueError(f"Unknown model_name '{model_name}'. Available: {list(registry.keys())}")
    return registry[model_name]()
