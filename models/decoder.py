import torch.nn as nn
from .utils import clones
from .layernorm_res import LayerNorm
from .layernorm_res import SublayerConnection

class DecoderLayer(nn.Module):
    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.size = size

        # Decoder 内部的 Masked Self-Attention
        self.self_attn = self_attn

        # Encoder-Decoder Cross-Attention
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        # 三种子层
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        # memory：Encoder 的输出
        # m：使用一个简短的变量名表示 Encoder 输出
        m = memory

        # 第一个子层：Masked Self-Attention
        # tgt_mask：屏蔽未来位置，防止模型看到后续 Token
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))

        # 第二个子层：Encoder-Decoder Cross-Attention
        # src_mask：屏蔽 Encoder 输入中的无效位置
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)

class Decoder(nn.Module):
    def __init__(self, layer, N):
        super(Decoder, self).__init__()

        # 将 DecoderLayer 深拷贝 N 份
        # 每一层具有独立的可学习参数
        self.layers = clones(layer, N)

        # Decoder 最后的 LayerNorm
        # layer.size = d_model
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        # 依次执行 N 个 DecoderLayer
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)

        # 所有 DecoderLayer 执行完毕后进行最终 LayerNorm
        return self.norm(x)
