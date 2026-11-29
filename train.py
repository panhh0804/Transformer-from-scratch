import argparse
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from os.path import exists
from torch.optim.lr_scheduler import LambdaLR
from torch.nn.parallel import DistributedDataParallel as DDP

from data.tokenizer import load_tokenizers, load_vocab
from data.dataloader import create_dataloaders

from training.mask import Batch
from training.loss import LabelSmoothing, SimpleLossCompute
from training.optimizer import rate
from training.trainer import TrainState, run_epoch

from models.transformer import make_model


def get_device(gpu=0):
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def empty_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def init_wandb(config):
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "wandb 未安装，请先运行 'pip install wandb' 并执行 'wandb login'。"
        ) from exc

    return wandb.init(
        project=config.get("wandb_project", "transformer-from-scratch"),
        name=config.get("wandb_run_name"),
        config=config,
    )


def train_worker(
    gpu,
    ngpus_per_node,
    vocab_src,
    vocab_tgt,
    spacy_de,
    spacy_en,
    config,
    is_distributed=False,
):
    device = get_device(gpu)
    print(f"Train worker process using device: {device} for training", flush=True)
    if device.type == "cuda":
        torch.cuda.set_device(gpu)

    pad_idx = vocab_tgt["<blank>"]
    d_model = 512
    model = make_model(len(vocab_src), len(vocab_tgt), N=6).to(device)
    module = model
    is_main_process = True

    if is_distributed:
        dist.init_process_group(
            "nccl", init_method="env://", rank=gpu, world_size=ngpus_per_node
        )
        model = DDP(model, device_ids=[gpu])
        module = model.module
        is_main_process = gpu == 0

    wandb_run = None
    if config.get("use_wandb", False) and is_main_process:
        wandb_run = init_wandb(config)

    criterion = LabelSmoothing(
        size=len(vocab_tgt), padding_idx=pad_idx, smoothing=0.1
    ).to(device)

    train_dataloader, valid_dataloader = create_dataloaders(
        device,
        vocab_src,
        vocab_tgt,
        spacy_de,
        spacy_en,
        batch_size=config["batch_size"] // ngpus_per_node,
        max_padding=config["max_padding"],
        is_distributed=is_distributed,
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["base_lr"], betas=(0.9, 0.98), eps=1e-9
    )
    lr_scheduler = LambdaLR(
        optimizer=optimizer,
        lr_lambda=lambda step: rate(
            step, d_model, factor=1, warmup=config["warmup"]
        ),
    )
    train_state = TrainState()

    for epoch in range(config["num_epochs"]):
        if is_distributed:
            train_dataloader.sampler.set_epoch(epoch)
            valid_dataloader.sampler.set_epoch(epoch)

        model.train()
        print(f"[{device}] Epoch {epoch} Training ====", flush=True)
        train_loss, train_state = run_epoch(
            (Batch(b[0], b[1], pad_idx) for b in train_dataloader),
            model,
            SimpleLossCompute(module.generator, criterion),
            optimizer,
            lr_scheduler,
            mode="train+log",
            accum_iter=config["accum_iter"],
            train_state=train_state,
            wandb_run=wandb_run,
        )

        if is_main_process:
            file_path = "%s%.2d.pt" % (config["file_prefix"], epoch)
            torch.save(module.state_dict(), file_path)
        empty_cache(device)

        print(f"[{device}] Epoch {epoch} Validation ====", flush=True)
        model.eval()
        valid_loss, _ = run_epoch(
            (Batch(b[0], b[1], pad_idx) for b in valid_dataloader),
            model,
            SimpleLossCompute(module.generator, criterion),
            optimizer,
            lr_scheduler,
            mode="eval",
        )

        print(valid_loss)
        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch + 1,
                    "train/epoch_loss": float(train_loss),
                    "val/epoch_loss": float(valid_loss),
                },
                step=train_state.accum_step,
            )
        empty_cache(device)

    if is_main_process:
        file_path = "%sfinal.pt" % config["file_prefix"]
        torch.save(module.state_dict(), file_path)
    if wandb_run is not None:
        wandb_run.finish()
    # 销毁分布式进程组
    if is_distributed:
        dist.destroy_process_group()


def train_distributed_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config):
    if not torch.cuda.is_available():
        raise RuntimeError("Distributed training with NCCL requires CUDA GPUs.")
    ngpus = torch.cuda.device_count()
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12356"
    print(f"Number of GPUs detected: {ngpus}")
    print("Spawning training processes ...")
    mp.spawn(
        train_worker,
        nprocs=ngpus,
        args=(ngpus, vocab_src, vocab_tgt, spacy_de, spacy_en, config, True),
    )


def train_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config):
    if config["distributed"]:
        train_distributed_model(
            vocab_src, vocab_tgt, spacy_de, spacy_en, config
        )
    else:
        train_worker(
            0, 1, vocab_src, vocab_tgt, spacy_de, spacy_en, config, False
        )


def load_trained_model(
    use_wandb=False,
    wandb_project="transformer-from-scratch",
    wandb_run_name=None,
    num_epochs=8,
    batch_size=32,
):
    # 训练配置
    config = {
        "batch_size": batch_size,
        "distributed": False,
        "num_epochs": num_epochs,
        "accum_iter": 1,
        "base_lr": 1.0,
        "max_padding": 72,
        "warmup": 3000,
        "file_prefix": "multi30k_model_",
        "use_wandb": use_wandb,
        "wandb_project": wandb_project,
        "wandb_run_name": wandb_run_name,
    }

    # 模型权重文件路径
    model_path = "multi30k_model_final.pt"

    # 加载分词器
    spacy_de, spacy_en = load_tokenizers()

    # 加载词表
    vocab_src, vocab_tgt = load_vocab(spacy_de, spacy_en)

    # 如果模型权重不存在，则启动训练
    if not exists(model_path):
        train_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config)

    # 创建 Transformer 模型
    model = make_model(len(vocab_src), len(vocab_tgt), N=6)

    # 加载模型权重
    model.load_state_dict(
        torch.load(model_path, map_location="cpu")
    )

    # 切换到评估模式
    model.eval()

    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Train or load the Multi30k Transformer model.")
    parser.add_argument(
        "--use-wandb",
        action="store_true",
        help="Enable Weights & Biases live training tracking (default: disabled)",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="transformer-from-scratch",
        help="Weights & Biases project name (default: transformer-from-scratch)",
    )
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="Optional Weights & Biases run display name",
    )
    parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs (default: 8)")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size (default: 32)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = load_trained_model(
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
    )
