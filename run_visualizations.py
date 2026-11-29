import argparse
import os
import torch

from inference.decoding import greedy_decode
from models.transformer import make_model
from training.mask import Batch
from visualization.attention_viz import (
    record_attention_forward,
    viz_decoder_self,
    viz_decoder_src,
    viz_encoder_self,
)
from visualization.mechanism_plots import (
    plot_label_smoothing,
    plot_lr_schedule,
    plot_positional_encoding,
    plot_subsequent_mask,
)
from run_copy_task import train_and_evaluate_copy_task


def visualize_translation_checkpoint(
    checkpoint_path="multi30k_model_final.pt",
    layer=5,
    output_dir="outputs/visualizations",
):
    """
    加载训练好的 Multi30k 英德翻译权重，对验证集样本执行解码并导出三类注意力热力图。
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint '{checkpoint_path}' not found. Run 'python train.py' first to train Multi30k."
        )

    from data.dataloader import create_dataloaders
    from data.tokenizer import load_tokenizers, load_vocab

    device = torch.device("cpu")
    spacy_de, spacy_en = load_tokenizers()
    vocab_src, vocab_tgt = load_vocab(spacy_de, spacy_en)
    pad_idx = vocab_tgt["<blank>"]

    _, valid_dataloader = create_dataloaders(
        device,
        vocab_src,
        vocab_tgt,
        spacy_de,
        spacy_en,
        batch_size=1,
        is_distributed=False,
    )

    model = make_model(len(vocab_src), len(vocab_tgt), N=6)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    src_batch, _ = next(iter(valid_dataloader))
    rb = Batch(src_batch, None, pad=pad_idx)
    pred_ids = greedy_decode(model, rb.src, rb.src_mask, max_len=72, start_symbol=0)

    # 截取有效源序列与生成序列（保留至 </s>）
    eos_id = vocab_tgt["</s>"]
    valid_src_len = int((rb.src[0] != pad_idx).sum().item())
    src_trim = rb.src[:, :valid_src_len]

    pred_list = pred_ids[0].tolist()
    if eos_id in pred_list:
        pred_list = pred_list[: pred_list.index(eos_id) + 1]
    tgt_trim = torch.tensor([pred_list], dtype=torch.long, device=device)

    attn_batch = Batch(src_trim, tgt_trim, pad=pad_idx)
    record_attention_forward(
        model,
        attn_batch.src,
        attn_batch.src_mask,
        attn_batch.tgt,
        attn_batch.tgt_mask,
    )

    src_tokens = [vocab_src.get_itos()[idx] for idx in attn_batch.src[0].tolist()]
    tgt_tokens = [vocab_tgt.get_itos()[idx] for idx in attn_batch.tgt[0].tolist()]

    os.makedirs(output_dir, exist_ok=True)
    enc_path = os.path.join(output_dir, "translation_encoder_self_attn.png")
    dec_path = os.path.join(output_dir, "translation_decoder_self_attn.png")
    cross_path = os.path.join(output_dir, "translation_cross_attn.png")

    viz_encoder_self(model, layer=layer, src_tokens=src_tokens, save_path=enc_path)
    viz_decoder_self(model, layer=layer, tgt_tokens=tgt_tokens, save_path=dec_path)
    viz_decoder_src(model, layer=layer, tgt_tokens=tgt_tokens, src_tokens=src_tokens, save_path=cross_path)

    return [enc_path, dec_path, cross_path]


def main():
    parser = argparse.ArgumentParser(
        description="Generate Transformer mechanism visualizations inspired by The Annotated Transformer."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "mask", "pe", "lr", "ls", "copy_attn", "translation_attn"],
        help="Which visualization suite to generate (default: all)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/visualizations",
        help="Output directory for generated PNG charts (default: outputs/visualizations)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="multi30k_model_final.pt",
        help="Model checkpoint path for --mode translation_attn",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    generated = []

    if args.mode in ("all", "mask"):
        path = os.path.join(args.output_dir, "subsequent_mask.png")
        plot_subsequent_mask(size=20, save_path=path)
        generated.append(path)
        print(f"[OK] Saved causal & combined mask plot -> {path}")

    if args.mode in ("all", "pe"):
        path = os.path.join(args.output_dir, "positional_encoding.png")
        plot_positional_encoding(d_model=20, max_len=100, dims=(4, 5, 6, 7), save_path=path)
        generated.append(path)
        print(f"[OK] Saved positional encoding curves & heatmap -> {path}")

    if args.mode in ("all", "lr"):
        path = os.path.join(args.output_dir, "lr_schedule.png")
        plot_lr_schedule(total_steps=20000, save_path=path)
        generated.append(path)
        print(f"[OK] Saved Noam learning rate schedule curves -> {path}")

    if args.mode in ("all", "ls"):
        path = os.path.join(args.output_dir, "label_smoothing.png")
        plot_label_smoothing(save_path=path)
        generated.append(path)
        print(f"[OK] Saved label smoothing target & penalization plots -> {path}")

    if args.mode in ("all", "copy_attn"):
        _, copy_paths = train_and_evaluate_copy_task(
            output_dir=args.output_dir,
            save_plots=True,
        )
        generated.extend(copy_paths)

    if args.mode == "translation_attn":
        trans_paths = visualize_translation_checkpoint(
            checkpoint_path=args.checkpoint,
            output_dir=args.output_dir,
        )
        generated.extend(trans_paths)
        for p in trans_paths:
            print(f"[OK] Saved translation attention plot -> {p}")
    elif args.mode == "all" and os.path.exists(args.checkpoint):
        trans_paths = visualize_translation_checkpoint(
            checkpoint_path=args.checkpoint,
            output_dir=args.output_dir,
        )
        generated.extend(trans_paths)
        for p in trans_paths:
            print(f"[OK] Saved translation attention plot -> {p}")

    print(f"\nCompleted! Generated {len(generated)} visualization files in '{args.output_dir}'.")


if __name__ == "__main__":
    main()
