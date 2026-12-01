"""Pruning methods reported in the AFBP paper."""
from .base import BasePruner, register, get_pruner, available_pruners
from . import afbp, attention_afbp, global_attention_afbp, matched_global_afbp
from . import global_score_baselines, l1_norm, snip, taylor
PRUNER_ORDER = ["afbp", "l1norm", "snip", "taylor"]
