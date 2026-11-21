import copy
import torch.nn as nn

"""
浅拷贝（Shallow Copy）：
1. 只复制最外层对象，不递归复制内部嵌套对象。
2. 原对象与副本的内部对象仍然共享引用。
3. 修改内部对象，可能会同时影响原对象和副本。

深拷贝（Deep Copy）：
1. 递归复制对象及其内部嵌套对象。
2. 原对象与副本完全独立，内部参数也不共享。
3. 修改副本不会影响原对象。

使用 copy.deepcopy(module)：
1. 复制 N 个结构相同的 Module。
2. 每个 Module 的初始参数数值相同，但参数相互独立。
3. 训练时，各层可以根据自己的梯度独立更新参数。
4. 避免不同 EncoderLayer / DecoderLayer 共享同一套权重。

nn.ModuleList：
1. 将多个 Module 组织成一个 PyTorch 模块列表。
2. 自动注册其中所有 Module 的参数。
3. 使参数能够参与反向传播、优化器更新、GPU 迁移和模型保存。
"""

def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])