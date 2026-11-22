import torch
import torch.nn as nn

class LabelSmoothing(nn.Module):
    "Implement label smoothing."

    def __init__(self, size, padding_idx, smoothing=0.0):
        super(LabelSmoothing, self).__init__()

        # 使用 KL 散度计算预测概率分布与目标概率分布之间的差异
        # reduction="sum"：对所有元素的 Loss 求和
        self.criterion = nn.KLDivLoss(reduction="sum")

        # Padding Token 对应的 ID
        self.padding_idx = padding_idx

        # 正确类别的目标概率
        # 例如 smoothing=0.1，则 confidence=0.9
        self.confidence = 1.0 - smoothing

        # 标签平滑系数
        self.smoothing = smoothing

        # 词表大小
        self.size = size

        # 保存平滑后的目标概率分布，主要用于观察
        self.true_dist = None

    def forward(self, x, target):
        # 检查预测结果的词表维度是否与词表大小一致
        # x.shape = [batch_size, vocab_size]·
        assert x.size(1) == self.size

        # 复制预测结果的 Tensor，作为目标分布的初始化容器
        true_dist = x.detach().clone()

        # 将所有类别的概率初始化为平滑分配的概率
        # 每个非目标、非 Padding 类别分配 smoothing / (size - 2)，即减去两种类别
        true_dist.fill_(self.smoothing / (self.size - 2))

        # 将正确类别对应的概率设置为 confidence
        # target.shape = [batch_size] - unsqueeze(1)-> = [batch_size, 1]
        # scatter_：根据 target 指定的位置填入 confidence
        true_dist.scatter_(1, target.unsqueeze(1), self.confidence)

        # 将 Padding 类别对应的概率设置为 0
        true_dist[:, self.padding_idx] = 0

        # 找到目标序列中属于 Padding Token 的位置
        mask = torch.nonzero(target == self.padding_idx)

        # 如果存在 Padding Token
        if mask.numel() > 0:
            # 将对应位置的整行目标概率分布置为 0
            true_dist.index_fill_(0, mask.squeeze(1), 0.0)
         # 保存平滑后的目标概率分布
        self.true_dist = true_dist

        # 计算预测分布 x 与目标分布 true_dist 之间的 KL 散度
        return self.criterion(x, true_dist.clone().detach())

class SimpleLossCompute:
    def __init__(self, generator, criterion):
        # Generator：将 Decoder 输出映射到词表概率分布
        self.generator = generator

        # criterion：损失函数，这里传入 LabelSmoothing
        self.criterion = criterion

    def __call__(self, x, y, norm):
        # 将 Decoder 输出经过 Generator
        # x.shape: [batch_size, seq_len, vocab_size]
        x = self.generator(x)
        sloss = (
            self.criterion(
                # 将预测结果展平
                # [batch_size, seq_len, vocab_size]
                # -> [batch_size * seq_len, vocab_size]
                x.contiguous().view(-1, x.size(-1)), 
                y.contiguous().view(-1)
            )
            # 除以有效 Token 数量，得到归一化 Loss
            / norm
        )

        # sloss.detach() * norm：未归一化的 Loss，用于统计
        # sloss：归一化后的 Loss，用于反向传播
        return sloss.detach() * norm, sloss
