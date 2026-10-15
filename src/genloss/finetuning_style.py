"""Shared semantic styling for counting fine-tuning figures.

Colors identify scientific methods whenever method is the color encoding.
Markers, line styles, and hatches provide redundant encodings for grayscale
printing and common color-vision deficiencies.
"""

from __future__ import annotations

# Core method identities.
RAW_GRAY = "#6B7280"
LORA_ORANGE = "#E69F00"
OUTPUT_HEAD_GREEN = "#009E73"
LOGISTIC_PROBE_SKY = "#56B4E9"
MLP_PROBE_PURPLE = "#8E6BBE"
ATTENTION_BLUE = "#0072B2"
MLP_PURPLE = "#CC79A7"

METHOD_COLORS = {
    "raw": RAW_GRAY,
    "Raw": RAW_GRAY,
    "probe_logistic": LOGISTIC_PROBE_SKY,
    "logistic_probe": LOGISTIC_PROBE_SKY,
    "Logistic probe": LOGISTIC_PROBE_SKY,
    "probe_mlp": MLP_PROBE_PURPLE,
    "mlp_probe": MLP_PROBE_PURPLE,
    "MLP probe": MLP_PROBE_PURPLE,
    "MLP probe (0D replication)": MLP_PROBE_PURPLE,
    "output_layer": OUTPUT_HEAD_GREEN,
    "Output-layer FT": OUTPUT_HEAD_GREEN,
    "Output-head FT": OUTPUT_HEAD_GREEN,
    "lora": LORA_ORANGE,
    "LoRA": LORA_ORANGE,
    "Full LoRA": LORA_ORANGE,
    "Attention-only": ATTENTION_BLUE,
    "MLP-only": MLP_PURPLE,
    # A family knockout is colored by the learned residual family that remains.
    "Full, Attention off": MLP_PURPLE,
    "Full, MLP off": ATTENTION_BLUE,
}

COMPONENT_LINESTYLES = {
    "Raw": "--",
    "Full LoRA": "-",
    "Attention-only": "-",
    "MLP-only": "-",
    "Full, Attention off": ":",
    "Full, MLP off": ":",
}

COMPONENT_MARKERS = {
    "Raw": "o",
    "Full LoRA": "o",
    "Attention-only": "^",
    "MLP-only": "s",
    "Full, Attention off": "s",
    "Full, MLP off": "^",
}

COMPONENT_HATCHES = {
    "Raw": "..",
    "Full LoRA": "",
    "Attention-only": "//",
    "MLP-only": "xx",
    "Full, Attention off": "xx..",
    "Full, MLP off": "//..",
}
