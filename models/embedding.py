import torch.nn as nn
import math

class Embeddings(nn.Module):
    # vocab：词表大小
    # d_model：每个 Token 的 Embedding 维度
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        
        # 创建 Embedding 查找表
        # 权重矩阵 shape = [vocab, d_model]
        self.lut = nn.Embedding(vocab, d_model)
        # 保存 Embedding 维度
        self.d_model = d_model

    def forward(self, x):
        # x.shape = [b, l]
        # 输入是 Token ID，而不是 Token 的向量表示

        # 根据 Token ID，从 Embedding 矩阵中查找对应的向量
        # self.lut(x).shape = [b, l, d_model]

        """
        将 Embedding 向量乘以 sqrt(d_model) 进行缩放
        调整 Token Embedding 的数值尺度，
        与后面要相加的位置编码（Positional Encoding）处于合适的尺度范围
        """
        # 输出 shape = [b, l, d_model]
        return self.lut(x) * math.sqrt(self.d_model)