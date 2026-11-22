import torch

def subsequent_mask(size, device=None):
    # 生成因果 Mask
    attn_shape = (1, size, size)

    subsequent_mask = torch.triu(
        torch.ones(attn_shape, dtype=torch.bool, device=device),
        diagonal=1
    )
    return subsequent_mask == 0

class Batch:
    def __init__(self, src, tgt=None, pad=2):  # 2 = <blank>
        # 保存 Encoder 的输入序列
        self.src = src         # src.shape = [batch_size, src_len]
        # 生成 Source Padding Mask
        self.src_mask = (src != pad).unsqueeze(-2)  # src_mask.shape = [batch_size, 1, src_len]

        # 如果提供了 Target，则进行训练数据处理
        if tgt is not None:
            # tgt = [[BOS, I, love, AI, EOS]]
            # 输入 [[BOS, I, love, AI]] -> 预测 [[I, love, AI, EOS]]
           
            # Decoder 输入去掉 EOS
            self.tgt = tgt[:, :-1]

            # 训练目标去掉 BOS
            self.tgt_y = tgt[:, 1:]

            # 生成 Target Mask
            # 同时屏蔽 Padding Token 和未来 Token
            self.tgt_mask = self.make_std_mask(self.tgt, pad)

            # 统计训练目标中非 Padding Token 的数量，用于后续 Loss 归一化
            self.ntokens = (self.tgt_y != pad).sum()

    @staticmethod
    def make_std_mask(tgt, pad):
        # 生成 Target Padding Mask
        # shape = [batch_size, 1, tgt_len]
        tgt_mask = (tgt != pad).unsqueeze(-2)

        # 将 Padding Mask 与因果 Mask 结合
        # &：逻辑 AND
        subsequent = subsequent_mask(
            tgt.size(-1),
            device=tgt.device
        )

        tgt_mask = tgt_mask & subsequent
        return tgt_mask