"""
models 包初始化文件：统一导出核心模型构建接口。
"""

from .transformer import EncoderDecoder, make_model

__all__ = ["EncoderDecoder", "make_model"]
