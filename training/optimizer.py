def rate(step, model_size, factor, warmup):
    """
    Transformer 的动态学习率调整策略（Learning Rate Schedule）
    step：当前训练步数
    model_size：模型特征维度 d_model
    factor：学习率缩放系数
    warmup：预热步数
    """

    # 如果 step = 0，将其设置为 1
    # 因为后面存在 step ** (-0.5)
    # 0 的负指数运算会导致错误
    if step == 0:
        step = 1
    return factor * (
        model_size ** (-0.5) * min(step ** (-0.5), step * warmup ** (-1.5))
    )