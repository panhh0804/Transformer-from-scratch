import torch.nn as nn
import torch.nn.functional as F

class Generator(nn.Module):
    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()

        # 创建线性投影层
        # 输入维度：d_model
        # 输出维度：vocab（目标词表大小）
        # nn.Linear 内部包含可学习的权重 W 和偏置 b
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):

        # x.shape = [b, l, d_model]

        # 线性投影，将 Decoder 的特征维度映射到词表维度
        # self.proj(x).shape = [b, l, vocab]

        # 沿最后一个维度计算 Log Softmax
        # 将词表维度上的分数转换为对数概率
        # 输出 shape = [b, l, vocab]
        return F.log_softmax(self.proj(x), dim = -1)