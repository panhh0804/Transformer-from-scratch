import torch

from training.mask import Batch
from data.dataloader import create_dataloaders
from data.tokenizer import load_tokenizers, load_vocab
from inference.decoding import greedy_decode
from models import make_model


def check_outputs(
    valid_dataloader,
    model,
    vocab_src,
    vocab_tgt,
    n_examples=15,
    pad_idx=2,
    eos_string="</s>",
):
    results = [()] * n_examples

    # 创建一个 Iterator，依次获取不同的 Batch
    valid_iter = iter(valid_dataloader)

    for idx in range(n_examples):
        print("\nExample %d ========\n" % idx)

        b = next(valid_iter)
        rb = Batch(b[0], b[1], pad_idx)

        # 获取 Source 和 Target 对应的 Token
        src_tokens = [
            vocab_src.get_itos()[x] for x in rb.src[0] if x != pad_idx
        ]
        tgt_tokens = [
            vocab_tgt.get_itos()[x] for x in rb.tgt[0] if x != pad_idx
        ]

        print(
            "Source Text (Input)        : "
            + " ".join(src_tokens).replace("\n", "")
        )
        print(
            "Target Text (Ground Truth) : "
            + " ".join(tgt_tokens).replace("\n", "")
        )

        # 使用 Greedy Decoding 生成翻译结果
        model_out = greedy_decode(
            model, rb.src, rb.src_mask, 72, 0
        )[0]

        # 将 Token ID 转换回 Token，并截取 EOS 之前的内容
        model_txt = (
            " ".join(
                [vocab_tgt.get_itos()[x] for x in model_out if x != pad_idx]
            ).split(eos_string, 1)[0]
            + eos_string
        )

        print("Model Output               : " + model_txt.replace("\n", ""))

        results[idx] = (rb, src_tokens, tgt_tokens, model_out, model_txt)

    return results


def run_model_example(n_examples=5):

    print("Preparing Data ...")

    # 加载英语和德语分词器
    spacy_de, spacy_en = load_tokenizers()

    # 加载英语和德语词表
    vocab_src, vocab_tgt = load_vocab(spacy_de, spacy_en)

    # 创建验证集 DataLoader
    _, valid_dataloader = create_dataloaders(
        torch.device("cpu"),
        vocab_src,
        vocab_tgt,
        spacy_de,
        spacy_en,
        batch_size=1,
        is_distributed=False,
    )

    print("Loading Trained Model ...")

    # 创建 Transformer 模型
    model = make_model(len(vocab_src), len(vocab_tgt), N=6)

    # 加载训练好的模型权重
    model.load_state_dict(
        torch.load(
            "multi30k_model_final.pt",
            map_location=torch.device("cpu")
        )
    )

    # 切换到评估模式
    model.eval()

    print("Checking Model Outputs:")

    # 检查模型在验证集上的翻译结果
    example_data = check_outputs(
        valid_dataloader,
        model,
        vocab_src,
        vocab_tgt,
        n_examples=n_examples,
    )

    return model, example_data