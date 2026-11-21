import torch.nn as nn
import torch

class LayerNorm(nn.Module):
    # 每个 Token 内部，沿特征维度进行 Norm
    def __init__(self, features, eps = 1e-6):
        super(LayerNorm, self).__init__()

        # 可学习的缩放参数 gamma
        # shape = [features]
        self.a_2 = nn.Parameter(torch.ones(features))

        # 可学习的偏移参数 beta
        # shape = [features]
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
    
        # x.shape = [b, l, features]
        mean = x.mean(-1, keepdim = True)
        std = x.std(-1, keepdim = True)

        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2

class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        
        # 传入特征维度
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, sublayer):
        # Pre-Layer Normalization
        return x + self.dropout(sublayer(self.norm(x)))
