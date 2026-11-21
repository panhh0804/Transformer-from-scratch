import torch.nn as nn
from .utils import clones
from .layernorm_res import LayerNorm
from .layernorm_res import SublayerConnection

class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward

        # 创建两个独立的 SublayerConnection
        # 第一个用于 Self-Attention
        # 第二个用于 FFN
        # clones() 使用深拷贝，两个模块具有独立的参数
        self.sublayer = clones(SublayerConnection(size, dropout), 2)

        # 保存特征维度 d_model
        self.size = size

    def forward(self, x, mask):
        # 第一个子层：Multi-Head Self-Attention
        # Q、K、V 都来自同一个输入 x，因此是 Self-Attention
        # lambda x：将输入同时作为 Query、Key、Value
  
        # SublayerConnection 内部执行：
        # x + Dropout(SelfAttention(LayerNorm(x)))
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))

        # 第二个子层：Position-wise Feed-Forward Network
        # x + Dropout(FFN(LayerNorm(x)))
        return self.sublayer[1](x, self.feed_forward) 

class Encoder(nn.Module):
    def __init__(self, layer, N):
        super(Encoder, self).__init__()
       
        # 将 EncoderLayer 深拷贝 N 份
        # 每一份都是独立的 EncoderLayer
        self.layers = clones(layer, N)

        # Encoder 最后的 LayerNorm
        # layer.size = d_model
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        # 依次执行 N 个 EncoderLayer
        for layer in self.layers:
            x = layer(x, mask)

         # 所有 EncoderLayer 执行完毕后，对最终输出再进行一次 LayerNorm
        return self.norm(x)

