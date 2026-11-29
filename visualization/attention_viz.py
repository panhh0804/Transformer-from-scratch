import math
import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _save_or_return(fig, save_path=None, dpi=180):
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return fig


def get_encoder(model, layer):
    """提取指定层 Encoder Self-Attention 的注意力权重矩阵 [b, h, src_len, src_len]。"""
    return model.encoder.layers[layer].self_attn.attn


def get_decoder_self(model, layer):
    """提取指定层 Decoder Masked Self-Attention 的注意力权重矩阵 [b, h, tgt_len, tgt_len]。"""
    return model.decoder.layers[layer].self_attn.attn


def get_decoder_src(model, layer):
    """提取指定层 Decoder-Encoder Cross-Attention 的注意力权重矩阵 [b, h, tgt_len, src_len]。"""
    return model.decoder.layers[layer].src_attn.attn


def record_attention_forward(model, src, src_mask, tgt, tgt_mask):
    """
    在评估模式（关闭 Dropout）下执行一次前向传播，
    使各层 MultiHeadedAttention.attn 记录完整的归一化注意力分布。
    """
    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model(src, tgt, src_mask, tgt_mask)
    model.train(was_training)
    return out


def visualize_layer(
    model,
    layer,
    getter_fn,
    row_tokens,
    col_tokens,
    title=None,
    max_heads=8,
    annotate=False,
    save_path=None,
):
    """
    绘制指定层所有注意力头的权重热力图网格。
    对应 The Annotated Transformer 中的 visualize_layer / attn_map。

    纵轴（row_tokens）：Query 序列 Token
    横轴（col_tokens）：Key 序列 Token
    """
    attn_tensor = getter_fn(model, layer)
    if attn_tensor is None:
        raise RuntimeError(
            "Attention weights are None. Run a forward pass (e.g. record_attention_forward) before visualizing."
        )

    n_row = len(row_tokens)
    n_col = len(col_tokens)
    attn = attn_tensor[0, :, :n_row, :n_col].detach().cpu().numpy()
    num_heads = min(attn.shape[0], max_heads)

    ncols = min(4, num_heads)
    nrows = math.ceil(num_heads / ncols)
    fig_w = max(3.6 * ncols, 8.0)
    fig_h = max(3.4 * nrows, 4.0)

    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False)
    im = None

    for h in range(nrows * ncols):
        r_idx, c_idx = divmod(h, ncols)
        ax = axes[r_idx][c_idx]
        if h >= num_heads:
            ax.axis("off")
            continue

        head_map = attn[h]
        im = ax.imshow(head_map, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="equal")
        ax.set_title(f"Layer {layer} - Head {h}", fontsize=10.5, fontweight="bold")

        ax.set_xticks(range(n_col))
        ax.set_xticklabels(col_tokens, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticks(range(n_row))
        if c_idx == 0:
            ax.set_yticklabels(row_tokens, fontsize=8.5)
            ax.set_ylabel("Query Token", fontsize=9)
        else:
            ax.set_yticklabels([])

        if r_idx == nrows - 1:
            ax.set_xlabel("Key Token", fontsize=9)

        if annotate:
            for qr in range(n_row):
                for kc in range(n_col):
                    val = head_map[qr, kc]
                    text_color = "white" if val >= 0.55 else "#222222"
                    ax.text(kc, qr, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=6.5)

    if title:
        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.02)

    fig.tight_layout()
    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.86, pad=0.025)
        cbar.set_label("Attention Weight", fontsize=9.5)

    return _save_or_return(fig, save_path)


def viz_encoder_self(model, layer, src_tokens, save_path=None):
    """可视化指定层 Encoder Self-Attention。"""
    return visualize_layer(
        model=model,
        layer=layer,
        getter_fn=get_encoder,
        row_tokens=src_tokens,
        col_tokens=src_tokens,
        title=f"Encoder Self-Attention (Layer {layer})",
        save_path=save_path,
    )


def viz_decoder_self(model, layer, tgt_tokens, save_path=None):
    """可视化指定层 Decoder Masked Self-Attention。"""
    return visualize_layer(
        model=model,
        layer=layer,
        getter_fn=get_decoder_self,
        row_tokens=tgt_tokens,
        col_tokens=tgt_tokens,
        title=f"Decoder Masked Self-Attention (Layer {layer})",
        save_path=save_path,
    )


def viz_decoder_src(model, layer, tgt_tokens, src_tokens, save_path=None):
    """可视化指定层 Decoder-Encoder Cross-Attention。"""
    return visualize_layer(
        model=model,
        layer=layer,
        getter_fn=get_decoder_src,
        row_tokens=tgt_tokens,
        col_tokens=src_tokens,
        title=f"Decoder-Encoder Cross-Attention (Layer {layer})",
        save_path=save_path,
    )


def plot_training_curve(train_losses, valid_losses=None, title="Training & Validation Loss", save_path=None):
    """绘制按 Epoch 记录的训练与验证损失下降曲线。"""
    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.plot(epochs, train_losses, marker="o", linewidth=2.0, color="#1f77b4", label="Train Loss / Token")
    if valid_losses:
        ax.plot(epochs, valid_losses, marker="s", linewidth=2.0, color="#ff7f0e", label="Valid Loss / Token")

    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Loss per Token", fontsize=10)
    ax.set_xticks(epochs if len(epochs) <= 20 else range(1, len(epochs) + 1, max(1, len(epochs) // 10)))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9.5)
    fig.tight_layout()
    return _save_or_return(fig, save_path)
