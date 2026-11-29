"""Multimodal feature preparation (Text + Visual + Audio Prosody) for MELD."""
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from .config import OUTPUTS_DIR, PROJECT_ROOT, TrainConfig
from .datasets import EmotionSample, SPLITS, load_meld

CACHE_DIR = OUTPUTS_DIR / "cache"


def _extract_meld_text_features(
    meld_splits: Dict[str, List[EmotionSample]],
    model_path: str,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Extract L2-normalized contextual dialogue embeddings with local MiniLM."""
    cache_path = CACHE_DIR / "meld_text_ctx_minilm.pt"
    if cache_path.is_file():
        cached = torch.load(cache_path, weights_only=True, map_location="cpu")
        if all(len(cached.get(s, ())) == len(meld_splits[s]) for s in SPLITS):
            return cached

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    encoder = AutoModel.from_pretrained(str(model_path), local_files_only=True).to(device).eval()

    result: Dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for split in SPLITS:
            items = meld_splits[split]
            chunks = []
            for start in range(0, len(items), 96):
                texts = [x.text for x in items[start : start + 96]]
                inputs = tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                ).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    hidden = encoder(**inputs).last_hidden_state
                mask = inputs.attention_mask.unsqueeze(-1).float()
                pooled = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                chunks.append(F.normalize(pooled, dim=-1).cpu())
            result[split] = torch.cat(chunks, dim=0)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(result, cache_path)
    return result


def _load_or_extract_meld_visual(
    meld_splits: Dict[str, List[EmotionSample]],
    visual_backbone: str,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Reuse verified legacy R3D-18 cache if row-aligned, otherwise extract."""
    legacy_cache = PROJECT_ROOT / "experiments" / "cache" / "meld_video-r3d18-1e55656d72b8.pt"
    if legacy_cache.is_file():
        cached = torch.load(legacy_cache, weights_only=True, map_location="cpu")
        aligned = all(
            s in cached
            and len(cached[s][0]) == len(meld_splits[s])
            and torch.equal(cached[s][1].long(), torch.tensor([x.label for x in meld_splits[s]], dtype=torch.long))
            for s in SPLITS
        )
        if aligned:
            print("[Visual] Loaded aligned R3D-18 embeddings from experiments/cache/", flush=True)
            return {s: cached[s][0].float() for s in SPLITS}

    cache_path = CACHE_DIR / "meld_visual_r3d18.pt"
    if cache_path.is_file():
        cached = torch.load(cache_path, weights_only=True, map_location="cpu")
        if all(len(cached.get(s, ())) == len(meld_splits[s]) for s in SPLITS):
            return cached

    import cv2
    from torchvision.models.video import R3D_18_Weights, r3d_18

    model = r3d_18()
    weights = torch.load(visual_backbone, weights_only=True, map_location="cpu")
    model.load_state_dict(weights)
    model.fc = nn.Identity()
    model = model.to(device).eval()
    preprocess = R3D_18_Weights.KINETICS400_V1.transforms()

    def decode_video(path: Path) -> torch.Tensor | None:
        cap = cv2.VideoCapture(str(path))
        frames = []
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            wanted = np.linspace(0, max(n - 1, 0), 16, dtype=int)
            idx_set = {}
            for k in wanted:
                idx_set[int(k)] = idx_set.get(int(k), 0) + 1
            for i in range(max(n, 1)):
                if not cap.grab():
                    break
                if i in idx_set:
                    ok, frame = cap.retrieve()
                    if ok:
                        rgb = cv2.cvtColor(cv2.resize(frame, (171, 128)), cv2.COLOR_BGR2RGB)
                        frames.extend([rgb] * idx_set[i])
        finally:
            cap.release()
        if not frames:
            return None
        while len(frames) < 16:
            frames.append(frames[-1])
        return torch.from_numpy(np.stack(frames[:16])).permute(0, 3, 1, 2)

    result: Dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for split in SPLITS:
            feats, batch = [], []
            for item in meld_splits[split]:
                clip = decode_video(item.video_path)
                if clip is None:
                    clip = torch.zeros((16, 3, 128, 171), dtype=torch.uint8)
                batch.append(clip)
                if len(batch) == 12:
                    x = preprocess(torch.stack(batch).to(device))
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                        pred = model(x)
                    feats.append(F.normalize(pred.float(), dim=-1).cpu())
                    batch.clear()
            if batch:
                x = preprocess(torch.stack(batch).to(device))
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    pred = model(x)
                feats.append(F.normalize(pred.float(), dim=-1).cpu())
            result[split] = torch.cat(feats, dim=0)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(result, cache_path)
    return result


def _build_log_band_matrix(n_fft_bins: int = 201, n_bands: int = 24) -> torch.Tensor:
    """Create deterministic log-spaced spectral filterbank [n_fft_bins, n_bands]."""
    edges = np.unique(np.round(np.geomspace(1, n_fft_bins - 1, n_bands + 1)).astype(int))
    while len(edges) < n_bands + 1:
        edges = np.linspace(1, n_fft_bins - 1, n_bands + 1, dtype=int)
    mat = torch.zeros((n_fft_bins, n_bands), dtype=torch.float32)
    for b in range(n_bands):
        lo = int(edges[b])
        hi = max(lo + 1, int(edges[b + 1]))
        mat[lo:hi, b] = 1.0 / float(hi - lo)
    return mat


def _extract_meld_audio_prosody(meld_splits: Dict[str, List[EmotionSample]]) -> Dict[str, torch.Tensor] | None:
    """Decode 16kHz mono audio via PyAV and compute 128-d spectral + prosodic descriptors."""
    cache_path = CACHE_DIR / "meld_audio_prosody.pt"
    if cache_path.is_file():
        cached = torch.load(cache_path, weights_only=True, map_location="cpu")
        if all(len(cached.get(s, ())) == len(meld_splits[s]) for s in SPLITS):
            print("[Audio] Loaded cached 128-d prosody features", flush=True)
            return cached

    try:
        import av
    except ImportError:
        print("[Audio] PyAV not installed; falling back to Text + Visual bimodal fusion.", flush=True)
        return None

    band_mat = _build_log_band_matrix(n_fft_bins=201, n_bands=24)
    hann = torch.hann_window(400)

    def decode_clip_audio(path: Path) -> torch.Tensor:
        try:
            with av.open(str(path)) as container:
                if not container.streams.audio:
                    return torch.zeros(128, dtype=torch.float32)
                stream = container.streams.audio[0]
                resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
                chunks = []
                total_samples = 0
                max_samples = 16000 * 15
                for frame in container.decode(stream):
                    for resampled in resampler.resample(frame):
                        arr = resampled.to_ndarray().reshape(-1)
                        chunks.append(arr)
                        total_samples += len(arr)
                    if total_samples >= max_samples:
                        break
            if not chunks:
                return torch.zeros(128, dtype=torch.float32)
            wav = np.concatenate(chunks)[:max_samples].astype(np.float32) / 32768.0
            if len(wav) < 400:
                return torch.zeros(128, dtype=torch.float32)

            sig = torch.from_numpy(wav)
            frames = sig.unfold(0, 400, 160)  # [T, 400]
            spec = torch.fft.rfft(frames * hann.unsqueeze(0), dim=-1)
            power = spec.real.square() + spec.imag.square()  # [T, 201]
            bands = torch.log1p(power @ band_mat)  # [T, 24]
            rms = frames.square().mean(dim=-1).sqrt()  # [T]
            log_rms = torch.log1p(rms * 10.0).unsqueeze(-1)  # [T, 1]
            feat_seq = torch.cat([bands, log_rms], dim=-1)  # [T, 25]

            if feat_seq.size(0) > 1:
                deltas = feat_seq[1:] - feat_seq[:-1]
            else:
                deltas = torch.zeros_like(feat_seq)

            mu = feat_seq.mean(dim=0)
            sd = feat_seq.std(dim=0, unbiased=False)
            q90 = torch.quantile(feat_seq, 0.90, dim=0)
            d_mu = deltas.mean(dim=0)
            d_sd = deltas.std(dim=0, unbiased=False)

            dur_feat = torch.log1p(torch.tensor([len(wav) / 16000.0], dtype=torch.float32))
            silence_ratio = (rms < 0.01).float().mean().unsqueeze(0)
            signs = (sig >= 0)
            zcr = (signs[1:] != signs[:-1]).float().mean().unsqueeze(0)

            vec = torch.cat([mu, sd, q90, d_mu, d_sd, dur_feat, silence_ratio, zcr], dim=0)
            return F.normalize(vec, dim=0)
        except Exception:
            return torch.zeros(128, dtype=torch.float32)

    print("[Audio] Extracting 128-d prosody/spectral features from MELD .mp4 clips...", flush=True)
    result: Dict[str, torch.Tensor] = {}
    for split in SPLITS:
        vecs = [decode_clip_audio(item.video_path) for item in meld_splits[split]]
        result[split] = torch.stack(vecs, dim=0)
        print(f"  [Audio] {split}: {tuple(result[split].shape)}", flush=True)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(result, cache_path)
    return result


def load_meld_multimodal_features(
    cfg: TrainConfig,
) -> Dict[str, Tuple[Dict[str, torch.Tensor], torch.Tensor]]:
    """Prepare aligned (text, visual, [audio]) feature dictionaries for MELD 3-class task."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    meld_splits = load_meld(require_video=True)

    text_feats = _extract_meld_text_features(meld_splits, cfg.text_backbone, device)
    visual_feats = _load_or_extract_meld_visual(meld_splits, cfg.visual_backbone, device)
    audio_feats = _extract_meld_audio_prosody(meld_splits)

    feature_splits: Dict[str, Tuple[Dict[str, torch.Tensor], torch.Tensor]] = {}
    for split in SPLITS:
        labels = torch.tensor([x.label for x in meld_splits[split]], dtype=torch.long)
        mods = {
            "text": text_feats[split],
            "visual": visual_feats[split],
        }
        if audio_feats is not None:
            mods["audio"] = audio_feats[split]
        feature_splits[split] = (mods, labels)
    return feature_splits
