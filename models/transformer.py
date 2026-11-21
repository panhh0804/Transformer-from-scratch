import copy
import torch.nn as nn

from .encoder import Encoder, EncoderLayer
from .decoder import Decoder, DecoderLayer
from .attention import MultiHeadedAttention
from .feed_forward import PositionWiseFeedForward
from .positional_encoding import PositionalEncoding
from .embedding import Embeddings
from .generator import Generator


class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super(EncoderDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

        # Encoder 输入端的 Embedding + Positional Encoding
        self.src_embed = src_embed

         # Decoder 输入端的 Embedding + Positional Encoding
        self.tgt_embed = tgt_embed

        # 最终输出层，将 Decoder 输出映射到词表
        self.generator = generator

    def forward(self, src, tgt, src_mask, tgt_mask):
        # 先执行 Encoder，得到 Encoder 输出 memory
        # 再将 memory 传给 Decoder
        return self.decode(
            self.encode(src, src_mask), 
            src_mask, tgt, tgt_mask
        )

    def encode(self, src, src_mask):
        # Encoder 输入：
        # Token ID -> Embedding -> Positional Encoding
        # 再经过 Encoder
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        # Decoder 输入：
        # Token ID -> Embedding -> Positional Encoding
        # 再结合 Encoder 输出 memory 进行解码
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

def make_model(
        src_vocab, tgt_vocab, N = 6, d_model = 512, d_ff = 2048, h = 8, dropout = 0.1
):
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionWiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)

    model = EncoderDecoder(
        # Encoder：由 N 个 EncoderLayer 堆叠而成
        # 每个 EncoderLayer 使用独立的 Attention 和 FFN
        Encoder(
            EncoderLayer(d_model, c(attn), c(ff), dropout), N
        ),

        # Decoder：由 N 个 DecoderLayer 堆叠而成
        # 分别包含 Self-Attention、Cross-Attention 和 FFN
        Decoder(
            DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N
        ),

        # Encoder 输入端
        # Embedding + Positional Encoding
        # c(position) Encoder 和 Decoder 都从 position 那里复制一份过来
        nn.Sequential(Embeddings(d_model, src_vocab), c(position)),

        # Decoder 输入端
        # Embedding + Positional Encoding
        nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),

        # Generator：将 Decoder 输出映射到目标词表
        Generator(d_model, tgt_vocab),
    )

    # 初始化模型参数
    for p in model.parameters():
        # 只对维度大于 1 的参数进行初始化
        # 主要包括 Linear 和 Embedding 的权重矩阵
       
        if p.dim() > 1:
            # 使用 Xavier Uniform 初始化
            nn.init.xavier_uniform_(p)

    # 返回完整 Transformer 模型
    return model

