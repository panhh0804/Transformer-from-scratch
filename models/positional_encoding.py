import torch.nn as nn
import torch
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len = 5000):
        super(PositionalEncoding, self).__init__()
        assert d_model % 2 == 0

        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        
        # position.shape = [max_len, 1]
        # 增加一个维度，将 position 从 tensor 变成列向量，方便与 div_term 广播相乘
        position = torch.arange(0, max_len).unsqueeze(1)

        # 利用 exp 批量计算缩放项
        # exp(-log(10000^(2i/d_model)))

        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )

        # pe[:, 0::2]：选取 pe 的所有行、偶数列
        pe[:, 0::2] = torch.sin(position * div_term)
        
        # pe[:, 1::2]：选取 pe 的所有行、奇数列
        pe[:, 1::2] = torch.cos(position * div_term)

        # pe.unsqueeze(0).shape: [1, max_len, d_model]
        # 方便后续与 Batch 中的所有序列进行广播相加
        pe = pe.unsqueeze(0)

        # 将 pe 注册为 Buffer（缓冲区）
        # 1. 不作为可学习参数参与梯度更新
        # 2. 会随 model.to(device) 自动移动到对应设备
        # 3. 默认会保存在 model.state_dict() 中
        self.register_buffer("pe", pe)

    def forward(self, x):
         
        # x.shape = [b, l, d_model]
        # x 是 Embedding 层输出的 Token 向量

        # 取出与当前输入序列长度相同的位置编码
        # self.pe[:, :x.size(1)].shape = [1, l, d_model]

        # x + pe：通过 Broadcasting 将位置编码加到每个 Token 上
        x = x + self.pe[:, :x.size(1)].requires_grad_(False)

        # 对相加后的结果进行 Dropout
        # 输出 shape = [b, l, d_model]
        return self.dropout(x)