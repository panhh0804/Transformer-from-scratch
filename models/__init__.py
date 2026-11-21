"""
__init__.py 是 Python 包的初始化文件，主要作用：

1. 标记当前目录为 Python 包，使其可以被其他模块导入。
2. 管理包对外暴露的模块、类和函数，可以通过统一导入简化导入路径。

例如：
    from models.attention import MultiHeadAttention

可以简化为：
    from models import MultiHeadAttention

该文件可以为空，初期不需要写任何代码。
"""