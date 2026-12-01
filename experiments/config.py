# ============================================================================
# config.py — Central experiment configuration
# ----------------------------------------------------------------------------
# Research-grade pruning comparison suite for EfficientNet-V2 (S / M / L)
# applied to ASVspoof2019-LA spoofed-speech detection.
#
# The AFBP (Activation-Frequency-Based Pruning) composite score is:
#
#       score = W_FREQ · freq_norm  +  W_VAR · var_norm
#
# with W_FREQ = 0.6, W_VAR = 0.4 and Discriminability REMOVED (per request).
# Target structural sparsity is 40 %. Most methods apply it per prunable block;
# Network Slimming applies its published global BN-gamma threshold.
#
# NOTE ON PATHS
# -------------
# The dataset paths below are preserved from the user-provided `train_1.py`
# (ASVspoof2019-LA protocol layout). They are intentionally written with
# os.path.join so the same config runs on Linux and Windows. Override any of
# them at run time with the corresponding environment variable, e.g.
#       export ASV_TRAIN_BASE=/data/ASVspoof2019_LA_train/flac
# ============================================================================

import os
from typing import List

import torch


def _env(key: str, default: str) -> str:
    """Read an override from the environment, else use the provided default."""
    return os.environ.get(key, default)


def _env_int_list(key: str, default: List[int]) -> List[int]:
    """Read a comma-separated list of ints from the environment, else default.

    Example: export ASV_SEEDS=42,123,2024
    """
    raw = os.environ.get(key)
    if raw is None:
        return list(default)
    return [int(s.strip()) for s in raw.split(",") if s.strip()]


class Config:
    # ---- Dataset locations (preserved from the original train_1.py) --------
    TRAIN_BASE_PATH = _env("ASV_TRAIN_BASE", os.path.join("ASVspoof2019_LA_train", "flac"))
    DEV_BASE_PATH   = _env("ASV_DEV_BASE",   os.path.join("ASVspoof2019_LA_dev", "flac"))
    EVAL_BASE_PATH  = _env("ASV_EVAL_BASE",  os.path.join("ASVspoof2019_LA_eval", "flac"))

    TRAIN_PROTOCOL = _env(
        "ASV_TRAIN_PROTO",
        os.path.join("ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.train.trn.txt"),
    )
    DEV_PROTOCOL = _env(
        "ASV_DEV_PROTO",
        os.path.join("ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.dev.trl.txt"),
    )
    EVAL_PROTOCOL = _env(
        "ASV_EVAL_PROTO",
        os.path.join("ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt"),
    )
    REAL_FOLDER = "real"
    FAKE_FOLDER = "fake"

    # ---- Feature extraction (mel-spectrogram) — preserved verbatim ---------
    MAX_AUDIO_LEN = 16000
    SAMPLING_RATE = 16000
    N_MELS = 64
    N_FFT = 512
    HOP_LENGTH = 256

    # ---- Utterance coverage ablation --------------------------------------
    # ``first`` preserves the historical experiment exactly: audio is
    # cropped/padded to MAX_AUDIO_LEN and represented by one 64-frame crop.
    # ``full`` keeps the complete log-mel spectrogram. ``mean_logit`` preserves
    # the first full-utterance ablation (one random crop during training and
    # mean-pooled segment logits at evaluation). ``mean_embedding`` and
    # ``attention`` both sample several crops and use an utterance-level loss;
    # their only experimental difference is uniform versus learned weights.
    UTTERANCE_MODE = _env("ASV_UTTERANCE_MODE", "first")
    SEGMENT_FRAMES = 64
    SEGMENT_HOP = 64
    SEGMENT_FORWARD_BATCH = 64
    SEGMENT_AGGREGATION = "mean_logit"
    TRAIN_SEGMENTS_PER_UTTERANCE = 4
    ATTENTION_HIDDEN_DIM = 128
    ATTENTION_TYPE = "additive_tanh_softmax"
    TRAIN_SEGMENT_SAMPLING = "stratified_random_bins"
    # tqdm normally hides itself when a runner is launched through a Colab
    # subprocess. ``--show-progress`` flips this without changing computation.
    FORCE_PROGRESS = False
    PROGRESS_MININTERVAL = 5.0
    # Populated from the evaluation cache in full mode and persisted with each
    # result row so per-window hardware numbers are not mistaken for complete
    # utterance cost.
    EVAL_SEGMENTS_MEAN = 1.0
    EVAL_SEGMENTS_MEDIAN = 1.0
    EVAL_SEGMENTS_MAX = 1

    # ---- Optimisation ------------------------------------------------------
    BATCH_SIZE = 32
    EPOCHS = 25
    LEARNING_RATE = 1e-3

    FINETUNE_EPOCHS = 25
    FINETUNE_LR = 1e-5

    # ---- AFBP composite-score weights (Discriminability removed) -----------
    W_FREQ = 0.6            # weight on frequency (gradient-sensitivity) score
    W_VAR = 0.4             # weight on activation-variance score
    # Fraction of in-scope filters removed. Most methods apply this per block;
    # Network Slimming applies it globally across the in-scope BN gates.
    TARGET_SPARSITY = 0.40
    # Matched-FLOP global-allocation ablations. The default target reproduces
    # the measured reduction of the established 40%-per-layer structured runs.
    GLOBAL_TARGET_FLOP_REDUCTION = 0.3788588162772679
    GLOBAL_FLOP_TOLERANCE = 0.005
    GLOBAL_FLOP_SEARCH_STEPS = 16
    GLOBAL_MIN_LAYER_KEEP_FRACTION = 0.25
    GLOBAL_MIN_LAYER_KEEP_CHANNELS = 8

    # ---- Importance-calibration batches ------------------------------------
    # Number of mini-batches used to estimate gradient/activation statistics
    # for the data-dependent pruners (AFBP, Taylor, SNIP, GraSP).
    CALIB_BATCHES = 20

    # ---- Network Slimming sparsity regularisation --------------------------
    # Liu et al. (2017) require an L1 penalty on BN scale (gamma) factors so
    # they become sparse before ranking. Set to 0.0 to rank on the trained
    # gammas directly (a common lightweight variant).
    SLIMMING_L1_LAMBDA = 1e-4
    SLIMMING_SPARSITY_EPOCHS = 3

    # ---- Benchmark settings (latency / throughput) -------------------------
    BENCH_WARMUP = 10
    BENCH_ITERS = 50
    BENCH_THROUGHPUT_BATCH = 64

    # ---- Bookkeeping -------------------------------------------------------
    CACHE_FILE = _env("ASV_CACHE", "features_cache_effnet_LA_16k_64mel.pkl")
    # Full-length features are deliberately isolated from the historical
    # fixed-shape cache so an ablation can never silently mix preprocessing.
    FULL_CACHE_FILE = _env(
        "ASV_FULL_CACHE", "features_cache_effnet_LA_16k_64mel_full.pkl"
    )
    BASE_RESULTS_DIR = _env("ASV_RESULTS", "Outputs_Baseline_With_seeds")
    RANDOM_STATE = 42
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Multi-seed replication ---------------------------------------------
    # Every variant is trained/pruned/fine-tuned independently once per seed
    # in this list (fresh dense baseline each time), so downstream results
    # report mean ± CI over independent runs rather than a single trajectory.
    # Override with `--seeds 42 123 2024` on the CLI or ASV_SEEDS env var
    # (comma-separated, e.g. "42,123,2024"). Keep RANDOM_STATE as the single
    # canonical seed used by anything that must remain deterministic across
    # the whole process (e.g. dataset splitting, bootstrap resampling).
    SEEDS: List[int] = _env_int_list("ASV_SEEDS", [42, 123, 2024])

    # ---- Statistical-analysis layer (stats_analysis.py) ---------------------
    # These control ONLY the post-hoc statistical comparison of already-saved
    # predictions; they never affect training, pruning, or fine-tuning.
    N_BOOTSTRAP = 5000          # bootstrap resamples for CIs / paired bootstrap test
    N_PERMUTATION = 2000        # resamples for the paired permutation cross-check
    BOOTSTRAP_SEED = 12345      # dedicated seed for the stats layer (reproducible, independent of RANDOM_STATE)
    ALPHA = 0.05                # significance level for CIs and hypothesis tests
    # AFBP is compared primarily against these "strongest baseline" methods.
    # Must match pruner `name` attributes registered in pruners/__init__.py.
    STRONGEST_BASELINES: List[str] = ["l1norm", "l2norm", "taylor", "fpgm", "random", "slimming"]
    STATS_METRICS: List[str] = ["auc", "eer", "f1", "accuracy", "acer"]

    # ---- Model input shape (1-channel 64×64 log-mel image) -----------------
    INPUT_CHANNELS = 1
    INPUT_H = 64
    INPUT_W = 64

    @classmethod
    def example_inputs(cls, batch: int = 1) -> torch.Tensor:
        """A dummy input tensor used for dependency-graph tracing / benchmarks."""
        return torch.randn(batch, cls.INPUT_CHANNELS, cls.INPUT_H, cls.INPUT_W)


# Model-variant registry (constructors + ImageNet weight enums resolved lazily
# in models.py to avoid importing torchvision at config-import time).
MODEL_VARIANTS = ("EffNetV2_S", "EffNetV2_M", "EffNetV2_L")
