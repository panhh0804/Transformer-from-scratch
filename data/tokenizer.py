import subprocess
import spacy
import sys
import torch
from collections import Counter
from datasets import load_dataset
from os.path import exists

"""
    tokenize()
        单条文本 → Token 列表
            ↓
    yield_tokens()
        遍历数据集 → 逐条生成 Token 列表
            ↓
    build_vocabulary()
        Token → 统计词频 → 构建词表
            ↓
    load_vocab()
        保存词表 / 加载已有词表
"""


class Vocab:
    def __init__(self, tokens, default_index=0):
        self.itos = list(tokens)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.default_index = default_index

    def __len__(self):
        return len(self.itos)

    def __getitem__(self, token):
        return self.stoi.get(token, self.default_index)

    def __call__(self, tokens):
        return [self[tok] for tok in tokens]

    def set_default_index(self, index):
        self.default_index = index

    def get_stoi(self):
        return self.stoi

    def get_itos(self):
        return self.itos


def build_vocab_from_iterator(iterator, min_freq=1, specials=None):
    counter = Counter()
    for tokens in iterator:
        counter.update(tokens)
    vocab_tokens = list(specials or [])
    special_set = set(vocab_tokens)
    for tok, freq in counter.items():
        if freq >= min_freq and tok not in special_set:
            vocab_tokens.append(tok)
    return Vocab(vocab_tokens)


def load_multi30k():
    # 使用 HuggingFace datasets 加载 Multi30k 英德翻译数据集
    dataset = load_dataset("bentrevett/multi30k")
    train = [(row["de"], row["en"]) for row in dataset["train"]]
    val = [(row["de"], row["en"]) for row in dataset["validation"]]
    test = [(row["de"], row["en"]) for row in dataset["test"]]
    return train, val, test

def load_tokenizers():
    # 加载英语和德语的 spaCy 分词器
    try:
        spacy_de = spacy.load("de_core_news_sm")
    except OSError:
        subprocess.run(
            [sys.executable, "-m", "spacy", "download", "de_core_news_sm"],
            check=True
        )
        spacy_de = spacy.load("de_core_news_sm")
    
    try:
        spacy_en = spacy.load("en_core_web_sm")
    except OSError:
        subprocess.run(
                    [sys.executable, "-m", "spacy", "download", "en_core_news_sm"],
                    check=True
        )
        spacy_en = spacy.load("en_core_web_sm")
    return spacy_de, spacy_en

def tokenize(text, tokenizer):
    # 文本分词
    # text = "I love machine learning."
    # ["I", "love", "machine", "learning", "."]
    return [tok.text for tok in tokenizer.tokenizer(text)]

def yield_tokens(data_iter, tokenizer, index):
    # 遍历数据集并生成 Token
    for from_to_tuple in data_iter:

        # index：指定提取哪种语言
        # 0：德语，1：英语
        # tokenizer()：对提取出的文本进行分词
        # yield：逐次返回 Token 列表，生成一个生成器
        yield tokenizer(from_to_tuple[index])

# 构建德语和英语词表
def build_vocabulary(spacy_de, spacy_en):

    # 封装德语分词函数
    def tokenize_de(text):
        return tokenize(text, spacy_de)

    # 封装英语分词函数
    def tokenize_en(text):
        return tokenize(text, spacy_en)


    # 加载 Multi30k 训练集（仅使用训练集统计词频，避免验证集与测试集词表泄漏）
    train, _, _ = load_multi30k()

    print("Building German Vocabulary ...")
    vocab_src = build_vocab_from_iterator(
        yield_tokens(train, tokenize_de, index=0),

        # 普通 Token 至少出现 2 次才加入词表
        min_freq=2,
        specials=["<s>", "</s>", "<blank>", "<unk>"],
    )

    print("Building English Vocabulary ...")
    vocab_tgt = build_vocab_from_iterator(
        yield_tokens(train, tokenize_en, index=1),
        min_freq=2,
        specials=["<s>", "</s>", "<blank>", "<unk>"],
    )

    # 设置默认索引
    # 遇到词表中不存在的 Token 时，返回 <unk> 对应的 ID
    vocab_src.set_default_index(vocab_src["<unk>"])
    vocab_tgt.set_default_index(vocab_tgt["<unk>"])

    return vocab_src, vocab_tgt


def load_vocab(spacy_de, spacy_en):
    if not exists("vocab.pt"):
        vocab_src, vocab_tgt = build_vocabulary(spacy_de, spacy_en)
        
        # 将两个词表保存到 vocab.pt 文件
        torch.save((vocab_src, vocab_tgt), "vocab.pt")
    else:
        vocab_src, vocab_tgt = torch.load("vocab.pt", weights_only=False)
    print("Finished.\nVocabulary sizes:")
    print(len(vocab_src))
    print(len(vocab_tgt))
    return vocab_src, vocab_tgt 