import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import LambdaLR

from models.positional_encoding import PositionalEncoding
from training.mask import Batch, subsequent_mask
from training.optimizer import rate
from training.loss import LabelSmoothing


def _save_or_return(fig, save_path=None, dpi=180):
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return fig


def plot_subsequent_mask(size=20, save_path=None):
    """
    可视化 Decoder 的因果掩码（Subsequent Mask）以及“Padding + 因果”联合掩码。
    对应 The Annotated Transformer 中的 mask_example。
    """
    causal = subsequent_mask(size)[0].numpy().astype(int)

    # 构造一条长度为 10、末尾含 3 个 <pad>(ID=0) 的目标序列，展示 Batch.make_std_mask 的联合屏蔽效果
    sample_tgt = torch.LongTensor([[1, 5, 8, 3, 9, 4, 2, 0, 0, 0]])
    std_mask = Batch.make_std_mask(sample_tgt, pad=0)[0].numpy().astype(int)
    token_labels = ["<s>", "t1", "t2", "t3", "t4", "t5", "</s>", "<pad>", "<pad>", "<pad>"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), gridspec_kw={"wspace": 0.28})

    # 左图：20x20 纯因果掩码
    im0 = axes[0].imshow(causal, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    axes[0].set_title(f"Subsequent (Causal) Mask [{size} x {size}]", fontsize=11.5, fontweight="bold", pad=10)
    axes[0].set_xlabel("Key Position (Attended Token)", fontsize=10)
    axes[0].set_ylabel("Query Position (Current Step)", fontsize=10)
    ticks = list(range(0, size, 2))
    axes[0].set_xticks(ticks)
    axes[0].set_yticks(ticks)

    # 右图：10x10 Padding + 因果联合掩码
    im1 = axes[1].imshow(std_mask, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    axes[1].set_title("Padding + Causal Mask (Batch.make_std_mask)", fontsize=11.5, fontweight="bold", pad=10)
    axes[1].set_xlabel("Key Token", fontsize=10)
    axes[1].set_ylabel("Query Token", fontsize=10)
    axes[1].set_xticks(range(len(token_labels)))
    axes[1].set_xticklabels(token_labels, rotation=45, ha="right", fontsize=9)
    axes[1].set_yticks(range(len(token_labels)))
    axes[1].set_yticklabels(token_labels, fontsize=9)

    for r in range(std_mask.shape[0]):
        for c in range(std_mask.shape[1]):
            val = std_mask[r, c]
            color = "white" if val == 1 else "#555555"
            axes[1].text(c, r, str(val), ha="center", va="center", color=color, fontsize=8)

    cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.82, pad=0.03, ticks=[0, 1])
    cbar.ax.set_yticklabels(["0: Masked (-inf)", "1: Visible"])

    fig.suptitle("Transformer Decoder Masking Mechanism", fontsize=14, fontweight="bold", y=1.02)
    return _save_or_return(fig, save_path)


def plot_positional_encoding(d_model=20, max_len=100, dims=(4, 5, 6, 7), save_path=None):
    """
    可视化正弦/余弦位置编码在不同维度上的波长变化与二维编码矩阵。
    对应 The Annotated Transformer 中的 example_positional。
    """
    pe_curve = PositionalEncoding(d_model=d_model, dropout=0.0, max_len=max_len)
    y = pe_curve(torch.zeros(1, max_len, d_model))[0].detach().numpy()

    pe_matrix_dim = 64
    pe_full = PositionalEncoding(d_model=pe_matrix_dim, dropout=0.0, max_len=max_len)
    mat = pe_full.pe[0, :max_len, :].detach().numpy()

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={"height_ratios": [1, 1.15]})

    positions = list(range(max_len))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for idx, dim in enumerate(dims):
        trig_type = "sin" if dim % 2 == 0 else "cos"
        ax_top.plot(
            positions,
            y[:, dim],
            label=f"dim {dim} ({trig_type})",
            linewidth=2.0,
            color=palette[idx % len(palette)],
        )

    ax_top.set_title(
        f"Sinusoidal Positional Encoding Curves (d_model={d_model}, dims={list(dims)})",
        fontsize=12,
        fontweight="bold",
    )
    ax_top.set_xlabel("Token Position", fontsize=10)
    ax_top.set_ylabel("Encoding Value", fontsize=10)
    ax_top.set_xlim(0, max_len - 1)
    ax_top.set_ylim(-1.15, 1.38)
    ax_top.grid(True, linestyle="--", alpha=0.35)
    ax_top.legend(loc="upper right", ncol=len(dims), frameon=True, fontsize=9)

    im = ax_bot.imshow(mat.T, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto", origin="lower")
    ax_bot.set_title(
        f"2D Positional Encoding Matrix Heatmap (max_len={max_len}, d_model={pe_matrix_dim})",
        fontsize=12,
        fontweight="bold",
    )
    ax_bot.set_xlabel("Token Position", fontsize=10)
    ax_bot.set_ylabel("Embedding Dimension", fontsize=10)
    cbar = fig.colorbar(im, ax=ax_bot, pad=0.02)
    cbar.set_label("PE Value", fontsize=9)

    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_lr_schedule(configs=None, total_steps=20000, save_path=None):
    """
    可视化 Noam 动态学习率预热与逆平方根衰减曲线。
    对应 The Annotated Transformer 中的 example_learning_schedule。
    """
    if configs is None:
        configs = [
            (512, 1.0, 4000),
            (512, 1.0, 8000),
            (256, 1.0, 4000),
        ]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    steps = list(range(total_steps))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for idx, (model_size, factor, warmup) in enumerate(configs):
        dummy_model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(dummy_model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
        scheduler = LambdaLR(
            optimizer=optimizer,
            lr_lambda=lambda step, ms=model_size, f=factor, w=warmup: rate(step, ms, f, w),
        )
        lrs = []
        for _ in steps:
            lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()

        color = colors[idx % len(colors)]
        label = f"d_model={model_size}, factor={factor:g}, warmup={warmup}"
        ax.plot(steps, lrs, label=label, linewidth=2.2, color=color)
        ax.axvline(x=warmup, linestyle=":", linewidth=1.1, color=color, alpha=0.65)

    ax.set_title("Noam Learning Rate Schedule (Linear Warmup + Inverse Sqrt Decay)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Training Step", fontsize=10)
    ax.set_ylabel("Learning Rate", fontsize=10)
    ax.set_xlim(0, total_steps)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9.5)

    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_label_smoothing(save_path=None):
    """
    可视化 Label Smoothing 平滑后的目标分布矩阵与过度自信惩罚曲线。
    对应 The Annotated Transformer 中的 example_label_smoothing 与 penalization_visualization。
    """
    # 1. 目标分布矩阵示例：size=5, padding_idx=0, smoothing=0.4
    crit_dist = LabelSmoothing(size=5, padding_idx=0, smoothing=0.4)
    predict = torch.FloatTensor(
        [
            [0, 0.2, 0.7, 0.1, 0],
            [0, 0.2, 0.7, 0.1, 0],
            [0, 0.2, 0.7, 0.1, 0],
            [0, 0.2, 0.7, 0.1, 0],
            [0, 0.2, 0.7, 0.1, 0],
        ]
    )
    targets = torch.LongTensor([2, 1, 0, 3, 3])
    crit_dist((predict + 1e-9).log(), targets)
    true_dist = crit_dist.true_dist.detach().numpy()

    # 2. 过度自信惩罚曲线：size=5, padding_idx=0, smoothing=0.1
    crit_pen = LabelSmoothing(size=5, padding_idx=0, smoothing=0.1)
    xs = list(range(1, 100))
    losses = []
    for x in xs:
        d = x + 3.0
        pred_row = torch.FloatTensor([[0.0, x / d, 1.0 / d, 1.0 / d, 1.0 / d]])
        loss_val = crit_pen((pred_row + 1e-9).log(), torch.LongTensor([1])).item()
        losses.append(loss_val)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13, 5.2))

    # 左图：平滑后的目标概率分布矩阵
    im = ax_left.imshow(true_dist, cmap="YlGnBu", vmin=0.0, vmax=0.7, aspect="equal")
    ax_left.set_title("Smoothed Target Distribution (size=5, pad=0, eps=0.4)", fontsize=11.5, fontweight="bold")
    ax_left.set_xlabel("Vocabulary Class Index (0 = <blank>)", fontsize=10)
    ax_left.set_ylabel("Sample Row (Target ID)", fontsize=10)
    ax_left.set_xticks(range(5))
    ax_left.set_xticklabels(["0 (<pad>)", "1", "2", "3", "4"], fontsize=9)
    ax_left.set_yticks(range(5))
    ax_left.set_yticklabels([f"Row {i} (tgt={t.item()})" for i, t in enumerate(targets)], fontsize=9)

    for r in range(true_dist.shape[0]):
        for c in range(true_dist.shape[1]):
            val = true_dist[r, c]
            text_color = "white" if val >= 0.4 else "#222222"
            ax_left.text(c, r, f"{val:.3f}", ha="center", va="center", color=text_color, fontsize=8.5)

    fig.colorbar(im, ax=ax_left, fraction=0.046, pad=0.04)

    # 右图：KL 散度对过度自信预测的惩罚曲线
    ax_right.plot(xs, losses, color="#d62728", linewidth=2.2)
    min_idx = int(min(range(len(losses)), key=lambda i: losses[i]))
    opt_x = xs[min_idx]
    opt_loss = losses[min_idx]
    ax_right.scatter([opt_x], [opt_loss], color="#1f77b4", zorder=5, s=45)
    ax_right.axvline(x=opt_x, linestyle="--", color="#1f77b4", alpha=0.7)
    ax_right.annotate(
        f"Optimal Confidence\nx={opt_x} (p=0.90), loss={opt_loss:.4f}",
        xy=(opt_x, opt_loss),
        xytext=(opt_x + 12, opt_loss + 0.08),
        arrowprops={"arrowstyle": "->", "color": "#1f77b4"},
        fontsize=9,
    )
    ax_right.set_title("Overconfidence Penalization (eps=0.1, target=1)", fontsize=11.5, fontweight="bold")
    ax_right.set_xlabel("Logit Weight Ratio x for Correct Class (p = x / (x + 3))", fontsize=10)
    ax_right.set_ylabel("KL Divergence Loss", fontsize=10)
    ax_right.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("Label Smoothing Regularization Mechanism", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_or_return(fig, save_path)
