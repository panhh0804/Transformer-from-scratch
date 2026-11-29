import time
import torch
from dataclasses import dataclass

@dataclass
class TrainState:
    step: int = 0       # 累计处理的 Batch 数
    accum_step: int = 0 # 累计参数更新次数
    samples: int = 0    # 累计处理的样本数量
    tokens: int = 0     # 累计处理的 Token 数量

def run_epoch(
        data_iter,
        model,
        loss_compute,
        optimizer,
        schedule,
        mode = "train",
        accum_iter = 1,
        train_state = None,
        wandb_run = None,
):
    
    # 如果没有传入训练状态，则创建一个新的 TrainState
    if train_state is None:
        train_state = TrainState()

    # 判断当前是否为训练模式
    is_train = mode in ("train", "train+log")

    # 设置模型模式
    # True：训练模式
    # False：评估模式
    model.train(is_train)

    start = time.time()

    # 统计整个 Epoch 的 Loss 和有效 Token 数量
    total_tokens = 0
    total_loss = 0

    # 统计当前日志周期内处理的 Token 数量
    tokens = 0

    # 统计当前 Epoch 内完成的参数更新次数
    n_accum = 0


    # 训练开始前清空梯度
    if is_train:
        optimizer.zero_grad(set_to_none=True)

    # 遍历 DataLoader，逐个获取 Batch
    for i, batch in enumerate(data_iter):

        # 训练模式下计算梯度，验证模式下不计算梯度
        with torch.set_grad_enabled(is_train):

            # Transformer 前向传播
            # Encoder 输入：src、src_mask
            # Decoder 输入：tgt、tgt_mask
            out = model.forward(
                batch.src, batch.tgt, batch.src_mask, batch.tgt_mask
            )

            # 计算 Loss
            # loss：未归一化的 Loss，用于统计
            # loss_node：归一化后的 Loss，用于反向传播
            loss, loss_node = loss_compute(
                out, batch.tgt_y, batch.ntokens
            )

            batch_tokens = batch.ntokens.item()
            batch_loss = loss.item()
       
        if is_train:
            loss_node = loss_node / accum_iter
            # 反向传播，计算梯度
            loss_node.backward()

            # 更新训练状态
            train_state.step += 1
            train_state.samples += batch.src.shape[0]
            train_state.tokens += batch.ntokens.item()

            if (i + 1) % accum_iter == 0:
                # 根据累计梯度更新参数
                optimizer.step()

                # 清空梯度，准备下一轮累积
                optimizer.zero_grad(set_to_none=True)

                # 更新学习率
                schedule.step()

                # 更新参数更新次数
                n_accum += 1
                train_state.accum_step += 1

                # 若启用了 Weights & Biases，按参数更新步实时记录训练指标
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "train/step_loss": batch_loss / batch_tokens,
                            "train/lr": optimizer.param_groups[0]["lr"],
                            "train/samples": train_state.samples,
                            "train/tokens": train_state.tokens,
                        },
                        step=train_state.accum_step,
                    )

        # 累计 Loss 和 Token 数量
        total_loss += batch_loss
        total_tokens += batch_tokens
        tokens += batch_tokens

        # 每 40 个 Batch 打印一次训练信息
        if i % 40 == 1 and (mode == "train" or mode == "train+log"):
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start
            print(
                (
                    "Epoch Step: %6d | Accumulation Step: %3d | Loss: %6.2f "
                    + "| Tokens / Sec: %7.1f | Learning Rate: %6.1e"
                )
                % (i, n_accum, batch_loss / batch_tokens, tokens / elapsed, lr)
            )
            start = time.time()
            tokens = 0
            del loss
            del loss_node
    return total_loss / total_tokens, train_state
