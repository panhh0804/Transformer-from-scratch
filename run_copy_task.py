import argparse
import os
import torch
from torch.optim.lr_scheduler import LambdaLR

from data.dataset import data_gen
from inference.decoding import greedy_decode
from models.transformer import make_model
from training.loss import LabelSmoothing, SimpleLossCompute
from training.mask import Batch
from training.optimizer import rate
from training.trainer import TrainState, run_epoch
from visualization.attention_viz import (
    plot_training_curve,
    record_attention_forward,
    viz_decoder_self,
    viz_decoder_src,
    viz_encoder_self,
)


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def init_wandb(config):
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "wandb 未安装，请先运行 'pip install wandb' 并执行 'wandb login'。"
        ) from exc

    return wandb.init(
        project=config.get("wandb_project", "transformer-copy-task"),
        name=config.get("wandb_run_name"),
        config=config,
    )


def train_and_evaluate_copy_task(
    vocab_size=11,
    num_layers=2,
    d_model=128,
    d_ff=256,
    num_heads=8,
    batch_size=32,
    nbatches=20,
    num_epochs=12,
    warmup=100,
    seed=42,
    output_dir="outputs/visualizations",
    save_plots=True,
    use_wandb=False,
    wandb_project="transformer-copy-task",
    wandb_run_name=None,
):
    """
    训练并评估 The Annotated Transformer 中的合成复制任务（Copy Task），
    验证自回归贪心解码精度，支持可选的 Weights & Biases 动态日志记录，
    并导出损失曲线与三类多头注意力热力图。
    """
    torch.manual_seed(seed)
    device = select_device()
    print(f"[Copy Task] Using device: {device}")

    wandb_run = None
    if use_wandb:
        wandb_run = init_wandb(
            {
                "task": "copy_task",
                "vocab_size": vocab_size,
                "num_layers": num_layers,
                "d_model": d_model,
                "d_ff": d_ff,
                "num_heads": num_heads,
                "batch_size": batch_size,
                "nbatches": nbatches,
                "num_epochs": num_epochs,
                "warmup": warmup,
                "seed": seed,
                "device": str(device),
                "wandb_project": wandb_project,
                "wandb_run_name": wandb_run_name,
            }
        )

    criterion = LabelSmoothing(size=vocab_size, padding_idx=0, smoothing=0.0).to(device)
    model = make_model(
        vocab_size,
        vocab_size,
        N=num_layers,
        d_model=d_model,
        d_ff=d_ff,
        h=num_heads,
        dropout=0.1,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.5, betas=(0.9, 0.98), eps=1e-9)
    lr_scheduler = LambdaLR(
        optimizer=optimizer,
        lr_lambda=lambda step: rate(
            step, model_size=model.src_embed[0].d_model, factor=1.0, warmup=warmup
        ),
    )

    train_losses = []
    valid_losses = []
    train_state = TrainState()

    for epoch in range(num_epochs):
        model.train()
        train_loss, train_state = run_epoch(
            data_gen(vocab_size, batch_size, nbatches, device=device),
            model,
            SimpleLossCompute(model.generator, criterion),
            optimizer,
            lr_scheduler,
            mode="train",
            train_state=train_state,
            wandb_run=wandb_run,
        )

        model.eval()
        valid_loss, _ = run_epoch(
            data_gen(vocab_size, batch_size, 5, device=device),
            model,
            SimpleLossCompute(model.generator, criterion),
            optimizer,
            lr_scheduler,
            mode="eval",
        )
        train_losses.append(float(train_loss))
        valid_losses.append(float(valid_loss))
        print(
            f"[Epoch {epoch + 1:02d}/{num_epochs:02d}] "
            f"Train Loss: {float(train_loss):.4f} | Valid Loss: {float(valid_loss):.4f}"
        )
        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch + 1,
                    "train/epoch_loss": float(train_loss),
                    "val/epoch_loss": float(valid_loss),
                },
                step=train_state.accum_step,
            )

    # 在多组确定性序列上验证自回归贪心解码（Greedy Decoding）
    model.eval()
    test_sequences = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        [1, 10, 9, 8, 7, 6, 5, 4, 3, 2],
        [1, 3, 5, 7, 9, 2, 4, 6, 8, 10],
    ]
    correct_tokens = 0
    total_tokens = 0
    print("\n[Copy Task Greedy Decoding Evaluation]")
    for seq in test_sequences:
        src = torch.tensor([seq], dtype=torch.long, device=device)
        src_mask = torch.ones(1, 1, len(seq), dtype=torch.bool, device=device)
        pred = greedy_decode(model, src, src_mask, max_len=len(seq), start_symbol=1)[0].tolist()
        correct_tokens += sum(int(a == b) for a, b in zip(seq, pred))
        total_tokens += len(seq)
        print(f"  Input Sequence    : {seq}")
        print(f"  Predicted Sequence: {pred}")

    acc = 100.0 * correct_tokens / total_tokens
    print(f"  Token Copy Accuracy: {acc:.2f}% ({correct_tokens}/{total_tokens})\n")

    saved_files = []
    if save_plots:
        os.makedirs(output_dir, exist_ok=True)

        loss_path = os.path.join(output_dir, "copy_task_loss.png")
        plot_training_curve(
            train_losses,
            valid_losses,
            title="Copy Task Training & Validation Loss",
            save_path=loss_path,
        )
        saved_files.append(loss_path)

        # 取第一条测试序列记录最后一层的三类多头注意力分布
        demo_seq = test_sequences[0]
        demo_tensor = torch.tensor([demo_seq], dtype=torch.long, device=device)
        demo_batch = Batch(demo_tensor, demo_tensor, pad=0)
        record_attention_forward(
            model,
            demo_batch.src,
            demo_batch.src_mask,
            demo_batch.tgt,
            demo_batch.tgt_mask,
        )

        last_layer = num_layers - 1
        src_tokens = ["1(<bos>)" if t == 1 else str(t) for t in demo_seq]
        tgt_in_tokens = ["1(<bos>)" if t == 1 else str(t) for t in demo_seq[:-1]]
        tgt_query_labels = [
            f"{ demo_seq[i] }->{ demo_seq[i + 1] }" for i in range(len(demo_seq) - 1)
        ]

        enc_path = os.path.join(output_dir, "copy_task_encoder_self_attn.png")
        viz_encoder_self(model, layer=last_layer, src_tokens=src_tokens, save_path=enc_path)
        saved_files.append(enc_path)

        dec_self_path = os.path.join(output_dir, "copy_task_decoder_self_attn.png")
        viz_decoder_self(model, layer=last_layer, tgt_tokens=tgt_in_tokens, save_path=dec_self_path)
        saved_files.append(dec_self_path)

        cross_path = os.path.join(output_dir, "copy_task_cross_attn.png")
        viz_decoder_src(
            model,
            layer=last_layer,
            tgt_tokens=tgt_query_labels,
            src_tokens=src_tokens,
            save_path=cross_path,
        )
        saved_files.append(cross_path)

        print("[Saved Copy Task Visualizations]")
        for path in saved_files:
            print(f"  - {path}")

        if wandb_run is not None:
            import wandb

            wandb_run.log(
                {
                    "eval/token_copy_accuracy": acc,
                    "viz/encoder_self_attn": wandb.Image(enc_path),
                    "viz/decoder_self_attn": wandb.Image(dec_self_path),
                    "viz/cross_attn": wandb.Image(cross_path),
                },
                step=train_state.accum_step,
            )
    elif wandb_run is not None:
        wandb_run.log({"eval/token_copy_accuracy": acc}, step=train_state.accum_step)

    if wandb_run is not None:
        wandb_run.finish()

    return model, saved_files


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the synthetic Copy Task and visualize learned Transformer attention maps."
    )
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs (default: 12)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size per step (default: 32)")
    parser.add_argument("--nbatches", type=int, default=20, help="Batches per training epoch (default: 20)")
    parser.add_argument("--d-model", type=int, default=128, help="Model hidden dimension (default: 128)")
    parser.add_argument("--layers", type=int, default=2, help="Number of Encoder/Decoder layers (default: 2)")
    parser.add_argument("--heads", type=int, default=8, help="Number of attention heads (default: 8)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/visualizations",
        help="Directory to save loss and attention plots",
    )
    parser.add_argument("--no-viz", action="store_true", help="Skip saving visualization figures")
    parser.add_argument(
        "--use-wandb",
        action="store_true",
        help="Enable Weights & Biases live training tracking (default: disabled)",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="transformer-copy-task",
        help="Weights & Biases project name (default: transformer-copy-task)",
    )
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="Optional Weights & Biases run display name",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate_copy_task(
        num_layers=args.layers,
        d_model=args.d_model,
        d_ff=args.d_model * 2,
        num_heads=args.heads,
        batch_size=args.batch_size,
        nbatches=args.nbatches,
        num_epochs=args.epochs,
        seed=args.seed,
        output_dir=args.output_dir,
        save_plots=not args.no_viz,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
    )
