import torch
from training.mask import Batch

# 生成用于 Copy Task 的随机数据
def data_gen(V, batch_size, nbatches, device="cpu"):
    # V：词表大小
    # batch_size：每个 Batch 包含的序列数量
    # nbatches：总共生成多少个 Batch
    # device：数据所在设备（支持 cpu / mps / cuda）

    # 循环生成 nbatches 个 Batch
    for i in range(nbatches):
        
        # 随机生成 Token ID
        # 数值范围：[1, V-1]
        # data.shape = [batch_size, 10]
        # 每条序列长度为 10

        data = torch.randint(1, V, size=(batch_size, 10), device=device)

        # 将每条序列的第一个 Token 设置为 1
        # 1 作为起始 Token
        data[:, 0] = 1

        # 复制 data，作为 Encoder 的输入
        # requires_grad_(False)：不计算梯度
        # clone()：创建独立的数据副本
        # detach()：从计算图中分离
        src = data.requires_grad_(False).clone().detach()

        # 复制 data，作为 Decoder 的目标序列
        # 与 src 内容完全相同
        tgt = data.requires_grad_(False).clone().detach()

        # 将 src 和 tgt 封装成 Batch
        # 0：指定 Padding Token 的 ID
        # yield：逐次返回一个 Batch
        yield Batch(src, tgt, 0)