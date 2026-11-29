"""
Transformer 核心机制与注意力权重可视化模块。
参考 Harvard NLP《The Annotated Transformer》实现。
"""

from .mechanism_plots import (
    plot_subsequent_mask,
    plot_positional_encoding,
    plot_lr_schedule,
    plot_label_smoothing,
)
from .attention_viz import (
    get_encoder,
    get_decoder_self,
    get_decoder_src,
    record_attention_forward,
    visualize_layer,
    viz_encoder_self,
    viz_decoder_self,
    viz_decoder_src,
    plot_training_curve,
)

__all__ = [
    "plot_subsequent_mask",
    "plot_positional_encoding",
    "plot_lr_schedule",
    "plot_label_smoothing",
    "get_encoder",
    "get_decoder_self",
    "get_decoder_src",
    "record_attention_forward",
    "visualize_layer",
    "viz_encoder_self",
    "viz_decoder_self",
    "viz_decoder_src",
    "plot_training_curve",
]
