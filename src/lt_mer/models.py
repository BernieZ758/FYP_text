"""Neural architectures for Text, Video, Audio, and Gated Multimodal Emotion Recognition."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel


class CosineClassifier(nn.Module):
    """L2-normalized cosine similarity head compatible with GCL, KPS, FBL, and H2T."""

    def __init__(self, in_dim: int, num_classes: int = 3) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_norm = F.normalize(z, dim=-1)
        w_norm = F.normalize(self.weight, dim=-1)
        return F.linear(z_norm, w_norm)


class ResidualProjection(nn.Module):
    """Non-linear task-adaptation neck reshaping pretrained embeddings for long-tailed margins."""

    def __init__(self, in_dim: int, out_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.shortcut = nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.out_norm(self.shortcut(x) + self.net(x))
        return F.normalize(h, dim=-1)


class TextEmotionModel(nn.Module):
    """End-to-end fine-tunable Transformer encoder + Residual Projection + Cosine Classifier."""

    def __init__(
        self,
        model_path: str | Path,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        unfreeze_layers: int = 4,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(str(model_path), local_files_only=True)
        enc_dim = int(self.encoder.config.hidden_size)

        # Configure selective layer unfreezing for fast, stable RTX 4060 adaptation
        if unfreeze_layers == 0:
            for p in self.encoder.parameters():
                p.requires_grad = False
        elif unfreeze_layers > 0 and hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            for p in self.encoder.parameters():
                p.requires_grad = False
            layers = self.encoder.encoder.layer
            for layer in layers[-unfreeze_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True
            if hasattr(self.encoder, "pooler") and self.encoder.pooler is not None:
                for p in self.encoder.pooler.parameters():
                    p.requires_grad = True

        self.projector = ResidualProjection(enc_dim, hidden_dim, dropout=dropout)
        self.classifier = CosineClassifier(hidden_dim, num_classes=3)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        mean_pool = (out.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.projector(mean_pool)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(input_ids, attention_mask)
        cos_theta = self.classifier(z)
        return cos_theta, z


class GatedMultimodalEmotionModel(nn.Module):
    """Gated Cross-Modal Fusion network combining Text, Visual, and Audio representations.

    Designed with modality-reliability gating so majority-class visual ambiguity (e.g. neutral face)
    does not suppress minority-class affective cues in speech or dialogue text.
    """

    def __init__(
        self,
        dims: dict[str, int],
        hidden_dim: int = 256,
        dropout: float = 0.25,
        use_gating: bool = True,
    ) -> None:
        super().__init__()
        self.modalities = list(dims.keys())
        self.use_gating = use_gating and len(self.modalities) > 1
        self.adapters = nn.ModuleDict(
            {m: ResidualProjection(d, hidden_dim, dropout=dropout) for m, d in dims.items()}
        )
        if len(self.modalities) > 1:
            concat_dim = hidden_dim * len(self.modalities)
            self.gate_net = (
                nn.Sequential(
                    nn.Linear(concat_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, len(self.modalities)),
                )
                if self.use_gating
                else None
            )
            self.fusion_proj = ResidualProjection(concat_dim, hidden_dim, dropout=dropout)
        else:
            self.gate_net = None
            self.fusion_proj = None

        self.classifier = CosineClassifier(hidden_dim, num_classes=3)

    def encode(self, batch_feats: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        adapted = [self.adapters[m](batch_feats[m]) for m in self.modalities]
        if len(adapted) == 1:
            return adapted[0], None
        cat = torch.cat(adapted, dim=-1)
        if not self.use_gating or self.gate_net is None:
            return self.fusion_proj(cat), None
        gates = torch.softmax(self.gate_net(cat), dim=-1)  # [B, M]
        weighted_sum = sum(gates[:, idx : idx + 1] * adapted[idx] for idx in range(len(adapted)))
        fused = F.normalize(0.5 * weighted_sum + 0.5 * self.fusion_proj(cat), dim=-1)
        return fused, gates

    def forward(self, batch_feats: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        z, gates = self.encode(batch_feats)
        cos_theta = self.classifier(z)
        return cos_theta, z, gates
