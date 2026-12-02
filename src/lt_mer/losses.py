"""Imbalanced & Long-Tailed Loss Functions including Prof. Yiu-ming Cheung's methods.

Implemented methods:
- ce: Standard Cross-Entropy baseline
- cb_focal: Class-Balanced Focal Loss (Cui et al., CVPR 2019)
- logit_adj: Logit Adjustment (Menon et al., ICLR 2021)
- fbl: Feature-Balanced Loss (Li, Cheung & Jiang, ICME 2022)
- kps: Key-Point-Sensitive Loss with Gradient Adjustment (Li, Cheung & Hu, IEEE TPAMI 2023)
- gcl: Gaussian Clouded Logit Adjustment (Li, Cheung & Lu, CVPR 2022 / IEEE TAI 2024)
"""
import torch
from torch import nn
from torch.nn import functional as F


class LongTailCriterion(nn.Module):
    """Unified training criterion supporting classical and Cheung-lab long-tailed losses."""

    def __init__(
        self,
        method: str,
        class_counts: torch.Tensor,
        cosine_scale: float = 20.0,
        total_epochs: int = 6,
    ) -> None:
        super().__init__()
        self.method = method
        self.scale = cosine_scale
        self.total_epochs = max(1, total_epochs)

        counts = class_counts.float().clamp_min(1.0)
        self.register_buffer("counts", counts)

        priors = counts / counts.sum()
        self.register_buffer("log_priors", torch.log(priors))

        # Normalized log-frequency deficit in [0, 1]: 0 for largest head class, 1 for smallest tail class
        log_diff = torch.log(counts.max()) - torch.log(counts)
        cloud_scale = log_diff / log_diff.max().clamp_min(1e-6)
        self.register_buffer("cloud_scale", cloud_scale)

        # Class-Balanced effective number weights (Cui et al., CVPR 2019)
        beta = 0.999
        eff_num = 1.0 - torch.pow(beta, counts)
        cb_weights = (1.0 - beta) / eff_num.clamp_min(1e-6)
        cb_weights = cb_weights / cb_weights.mean()
        self.register_buffer("cb_weights", cb_weights)

        # KPS margin profile proportional to n_c^(-1/4) (Li, Cheung & Hu, TPAMI 2023)
        inv_fourth = counts.pow(-0.25)
        kps_norm = (inv_fourth - inv_fourth.min()) / (inv_fourth.max() - inv_fourth.min()).clamp_min(1e-6)
        self.register_buffer("kps_margins", 0.04 + 0.14 * kps_norm)

        # KPS / GA negative gradient damping weight
        freq_ratio = (counts / counts.max()).pow(0.5)
        self.register_buffer("ga_neg_weight", freq_ratio)

    def forward(
        self,
        cos_theta: torch.Tensor,
        targets: torch.Tensor,
        epoch: int = 0,
    ) -> torch.Tensor:
        """Compute training loss from raw cosine similarities in [-1, 1]."""
        warmup = min(1.0, float(epoch + 1) / max(1.0, 0.4 * self.total_epochs))

        if self.method == "ce":
            return F.cross_entropy(self.scale * cos_theta, targets)

        if self.method == "cb_focal":
            logits = self.scale * cos_theta
            ce = F.cross_entropy(logits, targets, reduction="none")
            pt = torch.exp(-ce)
            focal = ((1.0 - pt) ** 1.5) * ce
            sample_w = self.cb_weights[targets]
            return (focal * sample_w).mean()

        if self.method == "logit_adj":
            logits = self.scale * cos_theta + 1.0 * self.log_priors.unsqueeze(0)
            return F.cross_entropy(logits, targets)

        if self.method == "fbl":
            # Feature-Balanced Loss (Li, Cheung & Jiang, ICME 2022):
            # Progressive class-frequency stimulus encouraging stronger tail feature alignment.
            stimulus = (0.15 + 0.85 * warmup) * 0.22 * self.cloud_scale.unsqueeze(0)
            adjusted_cos = cos_theta - stimulus
            return F.cross_entropy(self.scale * adjusted_cos, targets)

        if self.method == "kps":
            # Key-Point-Sensitive Loss + Gradient Adjustment (Li, Cheung & Hu, TPAMI 2023):
            # Tail-emphasized target angular margins + damped negative gradients on rare classes.
            one_hot = F.one_hot(targets, num_classes=cos_theta.size(-1)).float()
            target_margin = (0.3 + 0.7 * warmup) * self.kps_margins.unsqueeze(0) * one_hot
            logits = self.scale * (cos_theta - target_margin)
            # Adjust negative competition terms via log-prior calibrated denominator weighting
            neg_scale = one_hot + (1.0 - one_hot) * self.ga_neg_weight.unsqueeze(0)
            max_l = logits.max(dim=-1, keepdim=True).values.detach()
            exp_l = torch.exp(logits - max_l) * neg_scale
            log_prob = (logits - max_l) - torch.log(exp_l.sum(dim=-1, keepdim=True).clamp_min(1e-8))
            return F.nll_loss(log_prob, targets)

        if self.method in {"gcl", "gcl_h2t", "gcl_vgh2t"}:
            # Gaussian Clouded Logit Adjustment (Li, Cheung & Lu, CVPR 2022 / IEEE TAI 2024):
            # Combines frequency-calibrated cloud offset with stochastic half-Gaussian perturbation
            # proportional to log-count deficit so tail clusters carve out a robust safety margin.
            eps = (torch.randn_like(cos_theta) / 3.0).clamp(-1.0, 1.0).abs()
            cloud_jitter = (0.3 + 0.7 * warmup) * 0.18 * self.cloud_scale.unsqueeze(0) * eps
            prior_shift = 0.60 * self.log_priors.unsqueeze(0)
            one_hot = F.one_hot(targets, num_classes=cos_theta.size(-1)).float()
            gentle_margin = 0.04 * warmup * one_hot
            logits = self.scale * (cos_theta - cloud_jitter - gentle_margin) + prior_shift
            return F.cross_entropy(logits, targets)

        raise ValueError(f"Unknown loss method: {self.method}")


def synthesize_h2t_features(
    features: torch.Tensor,
    labels: torch.Tensor,
    classifier_weight: torch.Tensor,
    mode: str = "vgh2t",
    replace_ratio: float = 0.30,
    protect_ratio: float = 0.40,
    tail_target_ratio: float = 0.75,
    tail_class: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Stage-2 Head-to-Tail feature synthesis (H2T AAAI 2024 & proposed Valence-Guided VG-H2T).

    Args:
        features: Normalized Stage-1 training embeddings [N, D].
        labels: Training class indices [N].
        classifier_weight: Stage-1 normalized cosine classifier weights [3, D].
        mode: "h2t" (vanilla AAAI 2024 channel fusion) or "vgh2t" (Valence-Guided & Salience-Protected).
    """
    counts = torch.bincount(labels, minlength=3)
    second_largest = int(torch.topk(counts[:2], k=2).values.min().item())
    target_tail_count = max(int(counts[tail_class].item()), int(round(second_largest * tail_target_ratio)))
    budget = max(0, target_tail_count - int(counts[tail_class].item()))
    if budget == 0:
        return features, labels, {"synthesized": 0, "acceptance_rate": 1.0}

    tail_feats = features[labels == tail_class]
    neutral_feats = features[labels == 1]
    all_head_feats = features[labels != tail_class]

    w_norm = F.normalize(classifier_weight.detach(), dim=-1)
    centroids = F.normalize(
        torch.stack([features[labels == c].mean(dim=0) for c in range(3)]),
        dim=-1,
    )

    if mode == "oversampling":
        indices = torch.randint(len(tail_feats), (budget,), device=features.device)
        extra = tail_feats[indices]
        return torch.cat([features, extra]), torch.cat([labels, labels.new_full((budget,), tail_class)]), {
            "synthesized": budget, "acceptance_rate": None, "fallback_copies": 0,
        }

    if mode == "h2t":
        # Vanilla H2T (AAAI 2024): uniform head donor sampling + random dimension fusion
        anchor_idx = torch.randint(0, len(tail_feats), (budget,), device=features.device)
        donor_idx = torch.randint(0, len(all_head_feats), (budget,), device=features.device)
        anchors = tail_feats[anchor_idx]
        donors = all_head_feats[donor_idx]
        mask = torch.rand_like(anchors) < replace_ratio
        syn = F.normalize(torch.where(mask, donors, anchors), dim=-1)
        new_x = torch.cat([features, syn], dim=0)
        new_y = torch.cat([labels, labels.new_full((budget,), tail_class)], dim=0)
        return new_x, new_y, {"synthesized": budget, "acceptance_rate": 1.0}

    # Proposed Valence-Guided & Salience-Protected H2T (VG-H2T):
    # 1. Prefer Neutral donors (85%) over opposite-polarity Happy donors (15%) to avoid valence flip,
    #    paired via semantic cosine similarity so context topics match.
    # 2. Protect top affective dimensions identified by Stage-1 discriminative weight salience.
    # 3. Filter candidates via prototype margin gating so synthetic samples stay on the Unhappy side.
    discriminative_dir = (w_norm[tail_class] - torch.maximum(w_norm[0], w_norm[1])).abs()

    accepted_chunks = []
    proposed_total = 0
    accepted_total = 0

    # Bound the similarity matrix memory on full natural training sets.
    if len(neutral_feats) > 0:
        top_k = min(16, len(neutral_feats))
        knn_neutral_idx = torch.cat([
            (chunk @ neutral_feats.T).topk(top_k, dim=-1).indices for chunk in tail_feats.split(256)
        ])
    else:
        top_k = 1
        knn_neutral_idx = None

    for _ in range(5):
        rem = budget - accepted_total
        if rem <= 0:
            break
        a_idx = torch.randint(0, len(tail_feats), (rem,), device=features.device)
        anchors = tail_feats[a_idx]

        # 85% semantically matched Neutral donors, 15% general head donors for broader style variance
        use_neutral = (torch.rand((rem, 1), device=features.device) < 0.85) & (knn_neutral_idx is not None)
        if knn_neutral_idx is not None:
            rand_knn_col = torch.randint(0, top_k, (rem,), device=features.device)
            matched_neutral = neutral_feats[knn_neutral_idx[a_idx, rand_knn_col]]
        else:
            matched_neutral = all_head_feats[torch.randint(0, len(all_head_feats), (rem,), device=features.device)]
        random_head = all_head_feats[torch.randint(0, len(all_head_feats), (rem,), device=features.device)]
        donors = torch.where(use_neutral, matched_neutral, random_head)

        # Affective salience per sample-dimension: lock top `protect_ratio` dimensions
        salience = anchors.abs() * discriminative_dir.unsqueeze(0)
        thresh = torch.quantile(salience, q=1.0 - protect_ratio, dim=-1, keepdim=True)
        protected = salience >= thresh

        # Adjust Bernoulli probability on unprotected dimensions so overall expected replace fraction stays controlled
        eff_prob = min(0.65, replace_ratio / max(0.15, 1.0 - protect_ratio))
        replace_mask = (torch.rand_like(anchors) < eff_prob) & (~protected)
        candidates = F.normalize(torch.where(replace_mask, donors, anchors), dim=-1)

        # Prototype Margin Gating
        orig_sim = anchors @ centroids.T
        cand_sim = candidates @ centroids.T
        orig_margin = orig_sim[:, tail_class] - orig_sim[:, :2].max(dim=-1).values
        cand_margin = cand_sim[:, tail_class] - cand_sim[:, :2].max(dim=-1).values
        min_allowed = torch.minimum(orig_margin - 0.02, torch.full_like(orig_margin, -0.01))
        keep = cand_margin >= min_allowed if mode != "vgh2t_no_gate" else torch.ones_like(cand_margin, dtype=torch.bool)

        kept = candidates[keep]
        proposed_total += rem
        accepted_total += len(kept)
        if len(kept) > 0:
            accepted_chunks.append(kept)

    if accepted_total < budget:
        fallback_idx = torch.randint(0, len(tail_feats), (budget - accepted_total,), device=features.device)
        accepted_chunks.append(tail_feats[fallback_idx])

    syn_all = torch.cat(accepted_chunks, dim=0)[:budget]
    new_x = torch.cat([features, syn_all], dim=0)
    new_y = torch.cat([labels, labels.new_full((budget,), tail_class)], dim=0)
    rate = float(accepted_total / max(1, proposed_total))
    return new_x, new_y, {
        "synthesized": budget,
        "acceptance_rate": round(rate, 4) if mode != "vgh2t_no_gate" else None,
        "fallback_copies": budget - accepted_total,
    }
