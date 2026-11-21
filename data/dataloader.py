import torch
from torch.nn.functional import pad
from torch.utils.data import DataLoader
from torchtext.data.functional import to_map_style_dataset
from torch.utils.data.distributed import DistributedSampler
import torchtext.datasets as datasets

from .tokenizer import tokenize

def collate_batch(
        batch,  # 一个 Batch 的原始数据，每条数据包含 (src_text, tgt_text)
        src_pipeline,         # Source 的分词函数
        tgt_pipeline,      # Target 的分词函数
        src_vocab,
        tgt_vocab,
        device,
        max_padding = 128,        # 统一填充后的序列长度
        pad_id = 2, # Padding Token 对应的 ID
):
    """
        数据整理函数
        将一批原始文本转换成 Token ID，
        添加起始和结束 Token，
        通过 Padding 将所有序列补齐到相同长度组成 Tensor
    """
    # 创建起始 Token（BOS）
    # <s> 对应的 Token ID = 0
    bs_id = torch.tensor([0], device = device)

    # 创建结束 Token（EOS）
    # </s> 对应的 Token ID = 1
    eos_id = torch.tensor([1], device=device)

    # 分别保存处理后的 Source 和 Target 序列
    src_list, tgt_list = [], []

    # 遍历 Batch 中的每一组源语言和目标语言文本
    for(_src, _tgt) in batch:
        processed_src = torch.cat(
            [   
                # 添加 BOS
                bs_id, 

                # src_pipeline(_src)：对原始文本进行分词
                # src_vocab(...)：将 Token 转换为 Token ID
                # torch.tensor(...)：转换为 Tensor
                # dtype=torch.int64：指定数据类型为整数 
                torch.tensor(
                    src_vocab(src_pipeline(_src)),
                    dtype = torch.int64,
                    device = device,
                ),

                # 在序列末尾添加 EOS
                eos_id,

            ],
            0, # 沿第 0 维拼接
        )

        processed_tgt = torch.cat(
            [
                # 添加 BOS
                bs_id,
                # 分词并转换为 Token ID
                torch.tensor(
                    tgt_vocab(tgt_pipeline(_tgt)),
                    dtype=torch.int64,
                    device=device,
                ),
                # 添加 EOS
                eos_id,
            ],
            0,
        )

        # 将 Source 序列 Padding 到统一长度
        src_list.append(
            pad(
                processed_src,       
                # (左侧填充数量, 右侧填充数量)
                # 左侧不填充，右侧填充 max_padding - 当前序列长度
                (0, max_padding - len(processed_src)), 
                value = pad_id,
            )
        )
        

        # 将 Target 序列 Padding 到统一长度
        tgt_list.append(
            pad(
                processed_tgt,
                (0, max_padding - len(processed_tgt)),
                value=pad_id,
            )
        )

    # 将列表中的多个序列堆叠成一个 Tensor
    # src.shape = [batch_size, max_padding]
    src = torch.stack(src_list)

    # tgt.shape = [batch_size, max_padding]
    tgt = torch.stack(tgt_list)

    # 返回 Source 和 Target
    return (src, tgt)

def create_dataloaders(
        device,
        vocab_src,
        vocab_tgt,
        spacy_de,
        spacy_en,
        batch_size = 12000,
        max_padding = 128,
        is_distributed = True,
):
    # 封装德语分词函数
    def tokenize_de(text):
        return tokenize(text, spacy_de)

    # 封装英语分词函数
    def tokenize_en(text):
        return tokenize(text, spacy_en)

    # 定义 collate_fn，交给 DataLoader 调用
    # 将一批原始文本转换成 Token ID，并进行 Padding
    def collate_fn(batch):
        return collate_batch(
            batch,
            tokenize_de,
            tokenize_en,
            vocab_src,
            vocab_tgt,
            device,
            max_padding = max_padding,
            # 获取 <blank> 对应的 Token ID
            pad_id = vocab_src.get_stoi()["<blank>"],
        )

    # 加载 Multi30k 英德翻译数据集
    # 分别获取训练集、验证集和测试集

    train_iter, valid_iter, test_iter = datasets.Multi30k(
        language_pair = ("de", "en")
    )


    # 将训练集转换为 Map-style Dataset
    # 支持通过索引访问数据，并获取数据集长度

    train_iter_map = to_map_style_dataset(
        train_iter
    )

    # 根据是否使用分布式训练，创建训练集采样器
    # DistributedSampler：将数据集分配给不同的训练进程
    # 如果不使用分布式训练，则 sampler = None
    train_sampler = (
        DistributedSampler(train_iter_map) if is_distributed else None
    )

    valid_iter_map = to_map_style_dataset(
        valid_iter
    )

    valid_sampler = (
        DistributedSampler(valid_iter_map) if is_distributed else None
    )

    train_dataloader = DataLoader(
        train_iter_map,
        batch_size = batch_size,

        # 没有使用 DistributedSampler 时，由 DataLoader 负责打乱数据
        shuffle = (train_sampler is None),

        # 指定训练集采样器
        sampler = train_sampler,

        # 指定数据整理函数
        collate_fn = collate_fn,
    )

    valid_dataloader = DataLoader(
        valid_iter_map,
        batch_size=batch_size,
        shuffle = (valid_sampler is None),
        sampler = valid_sampler,
        collate_fn = collate_fn,
    )

    return train_dataloader, valid_dataloader
    
