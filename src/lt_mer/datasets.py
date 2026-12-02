"""Standardized 3-class long-tailed emotion datasets and controlled IR generator."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Dict, List, Optional
import unicodedata

from .config import CLASS_NAMES, DATASETS_DIR, TAIL_CLASS_INDEX

SPLITS = ("train", "dev", "test")
SENTIMENT_TO_IDX = {"positive": 0, "neutral": 1, "negative": 2}

# DailyDialog raw labels: 0=no emotion, 1=anger, 2=disgust, 3=fear,
# 4=happiness, 5=sadness, 6=surprise. Surprise is excluded from the 3-class task.
DAILYDIALOG_EMOTION_TO_LABEL = {
    0: 1,  # no emotion -> Neutral
    4: 0,  # happiness -> Happy
    1: 2,  # anger -> Unhappy
    2: 2,  # disgust -> Unhappy
    3: 2,  # fear -> Unhappy
    5: 2,  # sadness -> Unhappy
}


@dataclass
class EmotionSample:
    """Single standardized sample across text and multimodal datasets."""

    sample_id: str
    text: str
    label: int  # 0: Happy, 1: Neutral, 2: Unhappy
    video_path: Optional[Path] = None


def _polarity_to_idx(val: float) -> int:
    v = float(val)
    if v > 0:
        return 0
    if v < 0:
        return 2
    return 1


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_csv(path: Path) -> List[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _hash_group_split(rows: List[EmotionSample]) -> Dict[str, List[EmotionSample]]:
    """Deterministic leak-free 80/10/10 split grouped & deduplicated by normalized text."""
    seen = set()
    splits: Dict[str, List[EmotionSample]] = {s: [] for s in SPLITS}
    for item in rows:
        norm = " ".join(item.text.casefold().split())
        if not norm:
            continue
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        bucket = int(digest[:8], 16) % 10
        target = "test" if bucket == 0 else "dev" if bucket == 1 else "train"
        splits[target].append(EmotionSample(sample_id=digest[:16], text=item.text.strip(), label=item.label))
    return splits


def load_ecomreviews() -> Dict[str, List[EmotionSample]]:
    """EComReviews-BD English product reviews mapped to Happy / Neutral / Unhappy."""
    from openpyxl import load_workbook

    wb = load_workbook(DATASETS_DIR / "EComReviews-BD" / "Product_Reviews_ENGLISH.xlsx", read_only=True, data_only=True)
    raw_rows: List[EmotionSample] = []
    try:
        for sheet in wb:
            values = sheet.values
            headers = [str(col).strip().casefold().replace("_", " ") for col in next(values)]
            text_idx = next(
                i for i, h in enumerate(headers)
                if h in {"reviews", "review", "review text", "review english", "english review"}
            )
            label_idx = headers.index("sentiment")
            for idx, row in enumerate(values):
                if len(row) <= max(text_idx, label_idx):
                    continue
                txt, lab = row[text_idx], row[label_idx]
                if isinstance(txt, str) and txt.strip() and lab is not None:
                    raw_rows.append(EmotionSample(sample_id=f"ecom_{idx}", text=txt, label=_polarity_to_idx(lab)))
    finally:
        wb.close()
    return _hash_group_split(raw_rows)


def load_emowoz(subset: str = "all", *, target_only: bool = False) -> Dict[str, List[EmotionSample]]:
    """EmoWOZ task-oriented customer service dialogues with official dialogue-level splits."""
    folder = DATASETS_DIR / "EmoWOZ"
    if subset == "multiwoz":
        sources = ["multiwoz"]
    elif subset == "dialmage":
        sources = ["dialmage"]
    else:
        sources = ["dialmage", "multiwoz"]
    split_map = _read_json(folder / "data-split.json")
    output: Dict[str, List[EmotionSample]] = {s: [] for s in SPLITS}
    seen = set()

    for source in sources:
        docs = _read_json(folder / f"emowoz-{source}.json")
        for split in reversed(SPLITS) if target_only else SPLITS:
            for dlg_id in split_map[split][source]:
                if target_only:
                    key = (source, dlg_id)
                    if key in seen:
                        continue
                    seen.add(key)
                log = docs[dlg_id]["log"]
                for turn_idx, turn in enumerate(log):
                    gold = next((e for e in turn.get("emotion", []) if "sentiment" in e), None)
                    if gold is None:
                        continue
                    text = turn.get("text", "").strip()
                    if not target_only:
                        # Reconstruct up to three preceding turns with speaker role markers.
                        ctx_parts = []
                        for j in range(max(0, turn_idx - 3), turn_idx + 1):
                            t_text = log[j].get("text", "").strip()
                            if t_text:
                                role = "User" if any("sentiment" in e for e in log[j].get("emotion", [])) or j == turn_idx else "Agent"
                                ctx_parts.append(f"{role}: {t_text}")
                        text = " | ".join(ctx_parts)
                    # EmoWOZ sentiment: 0=neutral, 1=negative, 2=positive -> map to 0=Happy, 1=Neutral, 2=Unhappy
                    mapped_label = {2: 0, 0: 1, 1: 2}[gold["sentiment"]]
                    if target_only and not text:
                        continue
                    output[split].append(
                        EmotionSample(
                            sample_id=f"{source}:{dlg_id}:{turn_idx}",
                            text=text,
                            label=mapped_label,
                        )
                    )
    return output


def load_semeval() -> Dict[str, List[EmotionSample]]:
    """SemEval-2017 Task 4C/E topic tweets mapped to 3 classes with official test split."""
    folder = DATASETS_DIR / "SemEval2017-Task4-CE"
    raw: Dict[str, List[EmotionSample]] = {s: [] for s in SPLITS}
    for loc in ("train", "test"):
        for file in sorted((folder / loc).glob("*.txt")):
            split = "dev" if "dev" in file.name else loc
            for line in file.read_text(encoding="utf-8-sig").splitlines():
                parts = line.split("\t", 3)
                if len(parts) != 4:
                    continue
                item_id, topic, label, text = parts
                if text.strip():
                    raw[split].append(
                        EmotionSample(
                            sample_id=item_id.strip(),
                            text=f"Topic: {topic.strip()} | {text.strip()}",
                            label=_polarity_to_idx(label),
                        )
                    )
    # Deduplicate prioritizing official test -> dev -> train
    seen = set()
    deduped: Dict[str, List[EmotionSample]] = {s: [] for s in SPLITS}
    for split in reversed(SPLITS):
        for item in raw[split]:
            if item.sample_id not in seen:
                seen.add(item.sample_id)
                deduped[split].append(item)
    return deduped


def load_meld(require_video: bool = True) -> Dict[str, List[EmotionSample]]:
    """MELD 3-emotion subset (Joy -> Happy, Neutral -> Neutral, Sadness -> Unhappy) with dialogue context."""
    folder = DATASETS_DIR / "MELD"
    clips_root = folder / "three-class-clips"
    emotion_map = {"joy": 0, "neutral": 1, "sadness": 2}
    output: Dict[str, List[EmotionSample]] = {s: [] for s in SPLITS}

    for split in SPLITS:
        rows = _read_csv(folder / f"{split}_sent_emo.csv")
        by_dialogue: Dict[str, List[dict]] = defaultdict(list)
        for r in rows:
            by_dialogue[r["Dialogue_ID"]].append(r)

        for dlg_id, turns in by_dialogue.items():
            turns.sort(key=lambda x: int(x["Utterance_ID"]))
            for idx, turn in enumerate(turns):
                emo = turn["Emotion"].strip().lower()
                if emo not in emotion_map:
                    continue
                utt_id = turn["Utterance_ID"]
                clip_name = f"dia{dlg_id}_utt{utt_id}.mp4"
                clip_path = clips_root / split / clip_name
                if require_video and not clip_path.is_file():
                    continue
                # Include up to 2 previous turns in the same dialogue for conversational grounding
                history = []
                for prev in turns[max(0, idx - 2): idx]:
                    spk = prev.get("Speaker", "Speaker").strip()
                    utt = prev.get("Utterance", "").strip()
                    if utt:
                        history.append(f"{spk}: {utt}")
                cur_spk = turn.get("Speaker", "Speaker").strip()
                cur_utt = turn.get("Utterance", "").strip()
                full_text = (" | ".join(history) + " [TARGET] " if history else "") + f"{cur_spk}: {cur_utt}"
                output[split].append(
                    EmotionSample(
                        sample_id=f"{split}:dia{dlg_id}_utt{utt_id}",
                        text=full_text,
                        label=emotion_map[emo],
                        video_path=clip_path if clip_path.is_file() else None,
                    )
                )
    return output


def load_mvsa() -> Dict[str, List[EmotionSample]]:
    """MVSA-Multiple social posts with natural Unhappy tail (IR ~ 8.7)."""
    folder = DATASETS_DIR / "MVSA-Multiple" / "CLMLF"
    output: Dict[str, List[EmotionSample]] = {s: [] for s in SPLITS}
    for split in SPLITS:
        rows = _read_json(folder / f"{split}.json")
        for row in rows:
            txt = str(row.get("text", "")).strip()
            if txt:
                output[split].append(
                    EmotionSample(
                        sample_id=str(row["id"]),
                        text=txt,
                        label=int(row["emotion_label"]),
                    )
                )
    return output


def load_dailydialog(*, deduplicate_dialogues: bool = False) -> Dict[str, List[EmotionSample]]:
    """DailyDialog (Li et al., IJCNLP 2017) mapped to Happy / Neutral / Unhappy.

    Official splits: 11,118 train / 1,000 validation / 1,000 test dialogues.
    Raw labels: 0=no emotion, 1=anger, 2=disgust, 3=fear, 4=happiness,
    5=sadness, 6=surprise. Surprise utterances are excluded; the remaining
    labels are mapped to Happy (4), Neutral (0), and Unhappy (1, 2, 3, 5).
    """
    folder = DATASETS_DIR / "DailyDialog"
    split_dirs = {"train": "train", "dev": "validation", "test": "test"}
    output: Dict[str, List[EmotionSample]] = {s: [] for s in SPLITS}
    skipped_dialogues = 0
    seen = set()
    removed_punctuation = dict.fromkeys(
        code for code in range(0x110000) if unicodedata.category(chr(code)).startswith("P")
    ) if deduplicate_dialogues else {}

    for split in reversed(SPLITS) if deduplicate_dialogues else SPLITS:
        subdir = split_dirs[split]
        text_path = folder / subdir / f"dialogues_{subdir}.txt"
        emotion_path = folder / subdir / f"dialogues_emotion_{subdir}.txt"
        dialogues = defaultdict(list)
        with text_path.open(encoding="utf-8", errors="replace") as text_file, emotion_path.open(
            encoding="utf-8", errors="replace"
        ) as emotion_file:
            for dlg_idx, (text_line, emotion_line) in enumerate(zip(text_file, emotion_file, strict=True)):
                parts = text_line.rstrip("\r\n").split("__eou__")
                while parts and not parts[-1].strip():
                    parts.pop()
                utterances = [p.strip() for p in parts]
                emotions = [int(x) for x in emotion_line.split()]

                # One official training dialogue has an unlabeled extra trailing
                # utterance (12 texts vs 11 emotion labels). Drop the extra text
                # to preserve the official label count.
                if len(utterances) == len(emotions) + 1:
                    utterances = utterances[:-1]
                elif len(emotions) == len(utterances) + 1:
                    emotions = emotions[:-1]
                elif len(utterances) != len(emotions):
                    skipped_dialogues += 1
                    continue

                key = dlg_idx
                if deduplicate_dialogues:
                    key = tuple(
                        " ".join(unicodedata.normalize("NFKC", turn).casefold().translate(removed_punctuation).split())
                        for turn in utterances
                    )
                if key not in seen:
                    dialogues[key].append((dlg_idx, utterances, tuple(emotions)))

        if deduplicate_dialogues:
            seen.update(dialogues)
        for duplicates in dialogues.values():
            if len({row[2] for row in duplicates}) > 1:
                continue
            dlg_idx, utterances, emotions = duplicates[0]
            for utt_idx, (utterance, emotion) in enumerate(zip(utterances, emotions, strict=True)):
                label = DAILYDIALOG_EMOTION_TO_LABEL.get(emotion)
                if label is not None and utterance:
                    output[split].append(EmotionSample(f"dd_{split}_{dlg_idx}_{utt_idx}", utterance, label))

    if skipped_dialogues:
        print(f"[DailyDialog] skipped {skipped_dialogues} misaligned dialogues")
    return output


DATASET_LOADERS = {
    "dailydialog": load_dailydialog,
    "meld": lambda: load_meld(require_video=True),
    "mvsa": load_mvsa,
    "ecomreviews": load_ecomreviews,
    "emowoz_multiwoz": lambda: load_emowoz(subset="multiwoz"),
    "emowoz": lambda: load_emowoz(subset="all"),
    "semeval": load_semeval,
}


def apply_controlled_imbalance(
    samples: List[EmotionSample],
    target_ir: float,
    seed: int = 42,
) -> List[EmotionSample]:
    """Downsample training tail class (Unhappy) to reach target Imbalance Ratio = max(Happy, Neutral) / Unhappy."""
    if target_ir <= 0:
        return list(samples)
    by_class: Dict[int, List[EmotionSample]] = defaultdict(list)
    for s in samples:
        by_class[s.label].append(s)

    max_head = max(len(by_class[0]), len(by_class[1]))
    cur_tail = len(by_class[TAIL_CLASS_INDEX])
    desired_tail = max(8, int(round(max_head / target_ir)))
    if desired_tail >= cur_tail:
        return list(samples)

    rng = random.Random(seed)
    kept_tail = rng.sample(by_class[TAIL_CLASS_INDEX], desired_tail)
    combined = by_class[0] + by_class[1] + kept_tail
    rng.shuffle(combined)
    return combined


def summarize_split_counts(splits: Dict[str, List[EmotionSample]]) -> Dict[str, dict]:
    """Return class counts and imbalance ratios per split."""
    summary = {}
    for split, items in splits.items():
        cnt = Counter(x.label for x in items)
        counts = [cnt.get(i, 0) for i in range(len(CLASS_NAMES))]
        ir = round(max(counts[:2]) / max(1, counts[TAIL_CLASS_INDEX]), 2)
        summary[split] = {
            "total": len(items),
            "counts": dict(zip(CLASS_NAMES, counts)),
            "unhappy_pct": round(100.0 * counts[TAIL_CLASS_INDEX] / max(1, len(items)), 2),
            "imbalance_ratio": ir,
        }
    return summary
