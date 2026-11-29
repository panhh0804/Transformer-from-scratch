import torch
from training.mask import subsequent_mask

def greedy_decode(model, src, src_mask, max_len, start_symbol):
    memory = model.encode(src, src_mask)

    # 初始化 Decoder 输入序列
    # 创建形状为 [1, 1] 的 Tensor，并填入起始 Token（BOS）
    # type_as(src.data)：将 Tensor 转换为与 src.data 相同的类型
    # ys.shape = [1, 1]
    ys = torch.zeros(1, 1).fill_(start_symbol).type_as(src.data)

    # 循环生成 Token
    # max_len - 1：因为已经包含一个起始 Token（BOS）
    for i in range(max_len - 1):

        # 构造 Decoder 的因果 Mask
        # ys.size(1)：mask 需要覆盖当前已经生成的序列长度
        out = model.decode(
            memory, src_mask, ys, subsequent_mask(ys.size(1)).type_as(src.data)
        )

        # 取 Decoder 最后一个位置的输出
        # Generator：将 Decoder 输出映射到词表的 Log Probability，此时 prob dim=1 是词表维度
        prob = model.generator(out[:, -1])

        # 在词表维度上选择概率最大的 Token 
        # next_word：预测 Token 对应的 ID
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.data[0]

        # 将新生成的 Token 拼接到原序列末尾
        ys = torch.cat(
            [ys, torch.zeros(1, 1).type_as(src.data).fill_(next_word)], dim=1
        )
    return ys