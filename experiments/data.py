# ============================================================================
# data.py — Dataset loading & feature extraction
# ----------------------------------------------------------------------------
# The historical single-crop path remains available verbatim through
# ``Config.UTTERANCE_MODE == "first"``.  The opt-in ``"full"`` ablation keeps
# complete log-mel spectrograms, samples a random crop during training, and
# evaluates every utterance by aggregating all of its temporal segments.
# ============================================================================

import os
import pickle
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import soundfile as sf
import librosa
from tqdm.auto import tqdm

from config import Config


# ----------------------------------------------------------------------------
# Feature extraction (log-mel spectrogram, 64 × 64, single channel)
# ----------------------------------------------------------------------------
def extract_mel_features(
    filepath: str,
    config: Config,
    *,
    full_utterance: bool = False,
) -> np.ndarray:
    """Extract a log-mel representation.

    ``full_utterance=False`` is the original 1-second/64-frame preprocessing.
    ``full_utterance=True`` preserves every waveform sample and every mel
    frame; padding/cropping is deferred to the dataset so different segments
    of the same utterance can be seen across epochs.
    """
    try:
        audio, sr = sf.read(filepath)
        if sr != config.SAMPLING_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=config.SAMPLING_RATE)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if not full_utterance:
            if len(audio) > config.MAX_AUDIO_LEN:
                audio = audio[: config.MAX_AUDIO_LEN]
            else:
                audio = np.pad(audio, (0, config.MAX_AUDIO_LEN - len(audio)), "constant")
        elif len(audio) == 0:
            audio = np.zeros(config.N_FFT, dtype=np.float32)

        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=config.SAMPLING_RATE,
            n_mels=config.N_MELS,
            n_fft=config.N_FFT,
            hop_length=config.HOP_LENGTH,
        )
        log_mel = librosa.power_to_db(mel_spec, ref=np.max)
        if not full_utterance:
            if log_mel.shape[1] > config.SEGMENT_FRAMES:
                log_mel = log_mel[:, : config.SEGMENT_FRAMES]
            else:
                log_mel = np.pad(
                    log_mel,
                    [[0, 0], [0, config.SEGMENT_FRAMES - log_mel.shape[1]]],
                )
        # librosa may inherit float64 from soundfile.  The model consumes
        # float32, so storing float32 avoids doubling a large full cache.
        return np.asarray(log_mel, dtype=np.float32)
    except Exception as e:  # noqa: BLE001 (preserve original broad guard)
        print(f"⚠️ Error reading {filepath}: {e}")
        width = 1 if full_utterance else config.SEGMENT_FRAMES
        return np.zeros((config.N_MELS, width), dtype=np.float32)


def load_protocol(protocol_file, base_path, *, require_audio=True):
    """Read protocol order/labels and optionally require each FLAC to exist.

    Audio files are required while building a feature cache.  Once a validated
    cache exists, training only needs protocol metadata and cached features, so
    a later GPU runtime need not download the raw corpus again.
    """
    data = []

    with open(protocol_file, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        file_id = parts[1]
        label_str = parts[-1]

        label = 0 if label_str.lower() == "bonafide" else 1
        audio_path = os.path.join(base_path, f"{file_id}.flac")

        if not require_audio or os.path.exists(audio_path):
            data.append({"filename": file_id, "path": audio_path, "label": label})

    labels = np.array([d["label"] for d in data])
    counter = Counter(labels)
    print(
        f"{os.path.basename(protocol_file)} → {len(data)} samples | "
        f"Real: {counter[0]} | Fake: {counter[1]}"
    )
    return data, labels


def extract_or_load_features(data, config):
    print("\n" + "=" * 60 + "\nFEATURE EXTRACTION\n" + "=" * 60)
    full_utterance = config.UTTERANCE_MODE == "full"
    cache_file = config.FULL_CACHE_FILE if full_utterance else config.CACHE_FILE
    if full_utterance and os.path.abspath(cache_file) == os.path.abspath(config.CACHE_FILE):
        raise ValueError(
            "FULL_CACHE_FILE must differ from CACHE_FILE; otherwise the full-utterance "
            "ablation could overwrite the historical fixed-crop cache."
        )
    if os.path.exists(cache_file):
        print(f"Loading from cache: {cache_file}")
        try:
            with open(cache_file, "rb") as f:
                cache = pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError) as exc:
            raise RuntimeError(
                f"Feature cache is incomplete or corrupted: {cache_file}. "
                "Regenerate it from the raw FLAC files; a leftover .tmp file is "
                "never treated as a completed cache."
            ) from exc
        _validate_feature_cache(cache, data, config, full_utterance)
        return cache

    cache = {}
    for item in tqdm(
        data,
        desc="Processing Audio",
        unit="file",
        disable=False if config.FORCE_PROGRESS else None,
        mininterval=config.PROGRESS_MININTERVAL,
        dynamic_ncols=True,
    ):
        cache[item["filename"]] = extract_mel_features(
            item["path"], config, full_utterance=full_utterance
        )

    # Write then atomically replace.  An interrupted Colab/Drive write leaves
    # a .tmp file instead of a corrupt cache that looks complete next run.
    cache_parent = os.path.dirname(os.path.abspath(cache_file))
    os.makedirs(cache_parent, exist_ok=True)
    temporary = cache_file + ".tmp"
    with open(temporary, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, cache_file)
    _validate_feature_cache(cache, data, config, full_utterance)
    return cache


def _validate_feature_cache(cache, data, config, full_utterance):
    """Fail early when a fixed and full-length cache are accidentally mixed."""
    if not isinstance(cache, dict) or not cache:
        raise ValueError("Feature cache must be a non-empty dictionary")
    missing = [item["filename"] for item in data if item["filename"] not in cache]
    if missing:
        preview = ", ".join(missing[:10])
        raise KeyError(
            f"Feature cache is missing {len(missing)} protocol utterances; "
            f"first missing IDs: {preview}"
        )
    observed_widths = set()
    for item in data:
        feature = np.asarray(cache[item["filename"]])
        if feature.ndim == 2:
            observed_widths.add(feature.shape[1])
        valid_width = feature.shape[1] >= 1 if feature.ndim == 2 else False
        if feature.ndim != 2 or feature.shape[0] != config.N_MELS or not valid_width:
            raise ValueError(
                f"Invalid mel shape for {item['filename']}: {feature.shape}; "
                f"expected ({config.N_MELS}, T)"
            )
        if not full_utterance and feature.shape[1] != config.SEGMENT_FRAMES:
            raise ValueError(
                f"Fixed-crop mode requires ({config.N_MELS}, "
                f"{config.SEGMENT_FRAMES}) features, but {item['filename']} has "
                f"{feature.shape}. Use the separate full-utterance cache with "
                "--utterance-mode full."
            )
    if full_utterance and observed_widths == {config.SEGMENT_FRAMES}:
        raise ValueError(
            "The requested full-utterance cache contains only fixed 64-frame "
            "features. This is almost certainly the historical truncated pickle, "
            "which cannot support the ablation. Generate FULL_CACHE_FILE from the "
            "raw FLAC dataset."
        )


class ASVSpoofDataset(Dataset):
    def __init__(self, X, y):
        # X arrives as (N, 64, 64, 1); permute to (N, 1, 64, 64) for Conv2d.
        self.X = torch.FloatTensor(X).permute(0, 3, 1, 2)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def _pad_segment(feature: np.ndarray, frames: int) -> np.ndarray:
    """Right-pad one (mel, time) feature without altering existing frames."""
    if feature.shape[1] >= frames:
        return feature[:, :frames]
    return np.pad(feature, ((0, 0), (0, frames - feature.shape[1])))


def _evaluation_segments(feature: np.ndarray, frames: int, hop: int) -> np.ndarray:
    """Tile the complete time axis and include a final end-aligned segment."""
    if hop <= 0:
        raise ValueError(f"SEGMENT_HOP must be positive, got {hop}")
    total_frames = feature.shape[1]
    if total_frames <= frames:
        return _pad_segment(feature, frames)[None, ...]

    last_start = total_frames - frames
    starts = list(range(0, last_start + 1, hop))
    if starts[-1] != last_start:
        starts.append(last_start)
    return np.stack([feature[:, start : start + frames] for start in starts], axis=0)


def _segment_count(total_frames: int, frames: int, hop: int) -> int:
    if total_frames <= frames:
        return 1
    last_start = total_frames - frames
    return (last_start // hop) + 1 + int(last_start % hop != 0)


class FullUtteranceDataset(Dataset):
    """Lazy, variable-length feature dataset for the full-utterance ablation.

    Mean-logit training returns one random segment, preserving the original
    ablation. Attention training returns several temporally distributed random
    segments so the pooling head is learned with an utterance-level loss.
    Evaluation always returns every segment. The custom collate function
    flattens groups and carries an utterance-owner index used by ``engine.py``.
    """

    def __init__(self, data, labels, feature_cache, config, *, training: bool):
        self.files = [item["filename"] for item in data]
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.feature_cache = feature_cache
        self.frames = int(config.SEGMENT_FRAMES)
        self.hop = int(config.SEGMENT_HOP)
        self.training = training
        self.aggregation = str(config.SEGMENT_AGGREGATION)
        self.train_segments = int(config.TRAIN_SEGMENTS_PER_UTTERANCE)

    def _sample_training_segments(self, feature: np.ndarray) -> np.ndarray:
        """Sample diverse temporal regions without assigning segment labels.

        One start is drawn from each of several equal-width temporal bins. The
        resulting group receives a single utterance label after aggregation,
        which avoids pretending that every individual crop must contain a
        visible spoof cue.
        """
        last_start = max(0, feature.shape[1] - self.frames)
        if last_start == 0:
            return _pad_segment(feature, self.frames)[None, ...]
        count = min(self.train_segments, last_start + 1)
        boundaries = np.linspace(0, last_start + 1, count + 1, dtype=np.int64)
        starts = []
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            high = max(int(left) + 1, int(right))
            starts.append(int(torch.randint(int(left), high, (1,)).item()))
        return np.stack(
            [_pad_segment(feature[:, start : start + self.frames], self.frames)
             for start in starts],
            axis=0,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        feature = np.asarray(self.feature_cache[self.files[idx]], dtype=np.float32)
        if self.training:
            if self.aggregation in {"attention", "mean_embedding"}:
                segments = self._sample_training_segments(feature)
                return (
                    torch.from_numpy(np.ascontiguousarray(segments))[:, None, ...],
                    self.labels[idx],
                )
            last_start = max(0, feature.shape[1] - self.frames)
            start = int(torch.randint(last_start + 1, (1,)).item()) if last_start else 0
            segment = _pad_segment(feature[:, start : start + self.frames], self.frames)
            return torch.from_numpy(np.ascontiguousarray(segment))[None, ...], self.labels[idx]

        segments = _evaluation_segments(feature, self.frames, self.hop)
        segments = torch.from_numpy(np.ascontiguousarray(segments))[:, None, ...]
        return segments, self.labels[idx]


def collate_full_utterances(batch):
    """Flatten variable segment counts while retaining utterance membership."""
    segment_groups, labels = zip(*batch)
    counts = torch.tensor([segments.shape[0] for segments in segment_groups], dtype=torch.long)
    owners = torch.repeat_interleave(torch.arange(len(batch), dtype=torch.long), counts)
    return torch.cat(segment_groups, dim=0), owners, torch.stack(labels)


def create_datasets(
    train_data,
    train_labels,
    val_data,
    val_labels,
    test_data,
    test_labels,
    feature_cache,
    config,
):
    if config.UTTERANCE_MODE not in {"first", "full"}:
        raise ValueError(
            f"Unknown UTTERANCE_MODE={config.UTTERANCE_MODE!r}; expected 'first' or 'full'"
        )
    if config.SEGMENT_AGGREGATION not in {"mean_logit", "mean_embedding", "attention"}:
        raise ValueError(
            f"Unknown SEGMENT_AGGREGATION={config.SEGMENT_AGGREGATION!r}; "
            "expected 'mean_logit', 'mean_embedding', or 'attention'"
        )
    if (config.UTTERANCE_MODE != "full"
            and config.SEGMENT_AGGREGATION in {"mean_embedding", "attention"}):
        raise ValueError("Utterance-level embedding pooling requires UTTERANCE_MODE='full'")
    if int(config.TRAIN_SEGMENTS_PER_UTTERANCE) <= 0:
        raise ValueError("TRAIN_SEGMENTS_PER_UTTERANCE must be positive")

    if config.UTTERANCE_MODE == "full":
        all_data = train_data + val_data + test_data
        _validate_feature_cache(feature_cache, all_data, config, full_utterance=True)

        train_ds = FullUtteranceDataset(
            train_data, train_labels, feature_cache, config, training=True
        )
        val_ds = FullUtteranceDataset(
            val_data, val_labels, feature_cache, config, training=False
        )
        test_ds = FullUtteranceDataset(
            test_data, test_labels, feature_cache, config, training=False
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            collate_fn=(
                collate_full_utterances
                if config.SEGMENT_AGGREGATION in {"attention", "mean_embedding"}
                else None
            ),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_full_utterances,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_full_utterances,
        )
        eval_counts = np.asarray(
            [
                _segment_count(
                    np.asarray(feature_cache[item["filename"]]).shape[1],
                    config.SEGMENT_FRAMES,
                    config.SEGMENT_HOP,
                )
                for item in test_data
            ],
            dtype=np.int64,
        )
        config.EVAL_SEGMENTS_MEAN = float(eval_counts.mean())
        config.EVAL_SEGMENTS_MEDIAN = float(np.median(eval_counts))
        config.EVAL_SEGMENTS_MAX = int(eval_counts.max())
        print(
            "Full-utterance mode: "
            + (
                f"{config.TRAIN_SEGMENTS_PER_UTTERANCE} distributed random training "
                "segments with an utterance-level loss; "
                if config.SEGMENT_AGGREGATION in {"attention", "mean_embedding"}
                else "one random training crop; "
            )
            + f"evaluation segments={config.SEGMENT_FRAMES} frames, "
            f"hop={config.SEGMENT_HOP}, aggregation={config.SEGMENT_AGGREGATION}; "
            f"eval windows mean/median/max={config.EVAL_SEGMENTS_MEAN:.2f}/"
            f"{config.EVAL_SEGMENTS_MEDIAN:.0f}/{config.EVAL_SEGMENTS_MAX}"
        )
        # The fourth return value remains the source consumed by predict_full.
        # In fixed mode it is a Tensor; in full mode it is the segmented loader.
        return train_loader, val_loader, test_loader, test_loader, np.asarray(test_labels)

    config.EVAL_SEGMENTS_MEAN = 1.0
    config.EVAL_SEGMENTS_MEDIAN = 1.0
    config.EVAL_SEGMENTS_MAX = 1

    def build_array(data_list):
        files = [d["filename"] for d in data_list]
        features = np.stack([feature_cache[f] for f in files], axis=0)
        return np.expand_dims(features, axis=-1)

    X_train = build_array(train_data)
    X_val = build_array(val_data)
    X_test = build_array(test_data)

    train_ds = ASVSpoofDataset(X_train, train_labels)
    val_ds = ASVSpoofDataset(X_val, val_labels)
    test_ds = ASVSpoofDataset(X_test, test_labels)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False)

    x_test_tensor = torch.FloatTensor(X_test).permute(0, 3, 1, 2)

    return train_loader, val_loader, test_loader, x_test_tensor, test_labels


def build_dataloaders(config: Config):
    """Convenience wrapper matching the original __main__ data-loading block."""
    full_utterance = config.UTTERANCE_MODE == "full"
    cache_file = config.FULL_CACHE_FILE if full_utterance else config.CACHE_FILE
    require_audio = not os.path.isfile(cache_file)
    if not require_audio:
        print(
            f"Completed feature cache detected at {cache_file}; "
            "raw FLAC presence checks will be skipped."
        )

    train_data, train_labels = load_protocol(
        config.TRAIN_PROTOCOL, config.TRAIN_BASE_PATH, require_audio=require_audio
    )
    val_data, val_labels = load_protocol(
        config.DEV_PROTOCOL, config.DEV_BASE_PATH, require_audio=require_audio
    )
    test_data, test_labels = load_protocol(
        config.EVAL_PROTOCOL, config.EVAL_BASE_PATH, require_audio=require_audio
    )

    all_data = train_data + val_data + test_data
    cache = extract_or_load_features(all_data, config)

    return create_datasets(
        train_data,
        train_labels,
        val_data,
        val_labels,
        test_data,
        test_labels,
        cache,
        config,
    )
