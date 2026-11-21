import torch
import torch.nn as nn
import math

from .utils import clones

def attention(query, key, value, mask = None, dropout = None):

    # Batch Size, Attention Heads, 序列长度, 特征维度
    # query.shape = [b, h, l_q, d_k] 
    # key.shape   = [b, h, l_k, d_k]
    # value.shape = [b, h, l_k, d_v]

    # 获取 Query 最后一维的大小，即 d_k
    d_k = query.size(-1) 

    # 交换 Key 的最后两个维度
    # key.transpose(-2, -1).shape = [b, h, d_k, l_k]
    # Q @ K^T
    # scores.shape = [b, h, l_q, l_k]
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    # mask.shape 可以是 [b, 1, 1, l_k] 等可广播形状
    if mask is not None:
        # masked_fill(condition, value) 
        # 将满足 condition 条件的位置，替换成指定的 value
        # scores.shape = [b, h, l_q, l_k]
        scores = scores.masked_fill(mask == 0, float("-inf")) 
   
    # 沿最后一维（Key 序列维度）进行 Softmax
    # p_attn.shape = [b, h, l_q, l_k]
    p_attn = scores.softmax(dim = -1)

    # Dropout 作用于 Softmax 之后的注意力权重
    if dropout is not None:
        p_attn = dropout(p_attn)

    # Attention Weights @ Value
    # output.shape = [b, h, l_q, d_v]
    output = torch.matmul(p_attn, value)
    return output, p_attn

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout = 0.1):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        # assume d_v always equals d_k
        self.d_k = d_model // h
        self.h = h

        # 创建 qkv 的线性投影层和最后的输出层
        # 每个 Linear: d_model -> d_model
        self.linears = clones(nn.Linear(d_model, d_model), 4)

        # 保存 Attention 权重，方便后续可视化
        # 初始值为 None
        self.attn = None

        # Dropout层，作用于 Attention Weights
        self.dropout = nn.Dropout(p = dropout)

    def forward(self, query, key, value, mask = None):
        """
        输入形状：
        query.shape = [b, l_q, d_model]
        key.shape   = [b, l_k, d_model]
        value.shape = [b, l_k, d_model]
        """

        # unsqueeze():在指定的位置增加一个维度，这个维度的大小为 1
        # 如果提供了 Mask，在 Head 维度插入一个维度
        # mask.shape = [b, 1, l_k] -> mask.unsqueeze(1).shape = [b, 1, 1, l_k]
       
        if mask is not None:
            mask = mask.unsqueeze(1)

        nbatches = query.size(0)

        # 对 Q、K、V 分别进行线性投影，并拆分为多个 Head
        # [b, l_q, d_model] -> [b, h, l, d_k] 其余同理
       
        query, key, value = [
            # view() 将最后一个维度拆分为 Head 数量和每个 Head 的维度
            # view().shape = [b, l, h, d_k]
            
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            
            # zip() 把两个序列中的元素按位置配对
            # lin 是循环临时变量
            # lin(x).shape = [b, l, d_model] 输出数据的形状
            for lin, x in zip(self.linears, (query, key, value))
        ]


        # 调用 Scaled Dot-Product Attention
        # query.shape = [b, h, l_q, d_k]
        # key.shape   = [b, h, l_k, d_k]
        # value.shape = [b, h, l_k, d_k]

        # torch.matmul() 会将前面的 [b, h] 视为批次维度，
        # 分别对每个 Batch 中的每个 Head 执行矩阵乘法，
        # 从而并行计算不同 Head 的 Attention，无需使用 for 循环。
        #
        # 相当于分别计算：
        # head_1 = Attention(Q_1, K_1, V_1)
        # head_2 = Attention(Q_2, K_2, V_2)
        # ...
        # head_h = Attention(Q_h, K_h, V_h)
        
        x, self.attn = attention(
            query, key, value, mask = mask, dropout = self.dropout
        )

      
        # Concat 不同 head 的结果
        x = (
            # 将 Head 维度与 Sequence 维度交换，为合并做准备
            x.transpose(1, 2)
            # contiguous()：使 Tensor 在内存中连续存储，方便后续使用 view() 改变形状
            .contiguous()

            # view()：将多个 Head 的输出拼接起来: x.shape = [b, l_q, h * d_k]
            # 因为 h * d_k = d_model
            .view(nbatches, -1, self.h * self.d_k)
        )

        # 删除局部变量，释放不再需要的引用
        del query
        del key
        del value

        # 最后一个 Linear（W_O）进行输出投影
        # 输出形状 = [b, l_q, d_model]
        return self.linears[-1](x)


