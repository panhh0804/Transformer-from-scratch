import copy
import torch.nn as nn

"""
浅拷贝（Shallow Copy）：
只复制最外层对象，内部嵌套对象仍共享引用。

深拷贝（Deep Copy）：
递归复制对象及其内部对象，原对象与副本相互独立。

copy.deepcopy(module)：
1. 复制多个结构相同、初始参数相同的 Module。
2. 各 Module 的参数相互独立，可以分别训练和更新。
3. 避免不同 EncoderLayer / DecoderLayer 共享权重。

nn.ModuleList：
1. 将多个 Module 组织成模块列表。
2. 自动注册其中的参数，使其参与训练、GPU 迁移和模型保存。
"""
def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])