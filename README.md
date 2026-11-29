# Transformer 的基础实现

# Model

## 前置概念

nn\.Module：模型是带状态的计算树

一个模块通常包含

- 可学习参数

- 子模块

- 非学习但要随模型保存或迁移的缓冲区

## 环境准备

### 1. 创建环境与安装依赖

建议使用 **Python 3.10+** 创建独立虚拟环境，并按项目根目录下的 `requirements.txt` 安装依赖（训练脚本自动按 `CUDA -> MPS -> CPU` 顺序选择可用计算设备）：

```bash
conda create -n transformer python=3.10 -y
conda activate transformer
pip install -r requirements.txt
```

> 说明：项目通过 HuggingFace `datasets` 库加载 `Multi30k` 英德翻译数据集（`bentrevett/multi30k`），无需依赖已停止维护的 `torchtext`。

### 2. 下载分词器模型

项目基于 `spaCy` 对德语与英语文本进行分词。首次运行训练脚本时程序会自动检测并下载对应语言包，也可提前手动安装：

```bash
python -m spacy download de_core_news_sm
python -m spacy download en_core_web_sm
```

### 3. 运行整个项目

1. **启动训练与词表构建**  
   在项目根目录下直接运行主入口脚本（默认关闭 `wandb`，如需将损失与学习率曲线实时同步至 Weights & Biases 面板，先执行一次 `wandb login`，再附加 `--use-wandb` 参数即可）：

   ```bash
   # 默认本地训练（不启用 wandb）
   python train.py
   
   # 开启 Weights & Biases 动态监控（可选指定项目名与实验名）
   python train.py --use-wandb --wandb-project transformer-from-scratch --wandb-run-name multi30k-exp1
   ```

   执行流程如下：
   - 若本地不存在词表文件 `vocab.pt`，程序会自动加载 `Multi30k` 德英翻译数据集，统计词频并构建源语言与目标语言词表后保存至 `vocab.pt`；
   - 若本地不存在最终权重 `multi30k_model_final.pt`，程序会按 `train.py` 中 `load_trained_model()` 内的 `config` 配置启动训练，每个 Epoch 结束后保存对应检查点（如 `multi30k_model_00.pt`）并在验证集上计算损失，训练完成后输出 `multi30k_model_final.pt`；
   - 默认配置为单卡训练（`"distributed": False`）；如需在多卡环境下启用 DDP 分布式训练，可将 `train.py` 中的 `"distributed"` 设为 `True`。

2. **加载训练权重与推理验证**  
   当根目录下已生成 `vocab.pt` 与 `multi30k_model_final.pt` 后，再次运行 `python train.py` 会直接加载已保存的模型权重并切换至评估模式（`model.eval()`）；也可在 Python 环境中调用 `inference/decoding.py` 中的 `greedy_decode` 对输入序列执行贪心自回归解码生成译文。

3. **运行机制可视化与合成复制任务（无需下载数据集）**  
   项目参考 *The Annotated Transformer* 提供了独立的机制可视化脚本与合成复制任务（Copy Task）验证脚本，生成的图像默认保存至 `outputs/visualizations/` 目录（复制任务同样支持附加 `--use-wandb` 将训练过程与注意力热力图同步至 W&B）：

   ```bash
   # 一键生成掩码、位置编码、学习率调度、标签平滑及 Copy Task 注意力热力图
   python run_visualizations.py
   
   # 单独运行合成复制任务（附加 --use-wandb 可将动态训练指标与注意力图上传至 W&B）
   python run_copy_task.py
   python run_copy_task.py --use-wandb
   ```

## Attention

### Scaled Dot Product Attention

<p align="center">
  <img src="./pictures/scaled_dot_product_attention.png" alt="Scaled Dot-Product Attention" width="240" valign="middle">
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="./pictures/attention_matrix_calculation.png" alt="Attention Matrix Calculation" width="440" valign="middle">
</p>



```Python
def attention(query, key, value, mask = None, dropout = None):
    d_k = query.size(-1)
    # Q @ K^T
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
        
    p_attn = scores.softmax(dim = -1)
    
    if dropout is not None:
        p_attn = dropout(p_attn)
    
    # attention @ V
    output = torch.matmul(p_attn, value)
    return output, p_attn
```
### Multi\-Headed Attention

<p align="center">
  <img src="./pictures/multi_head_attention.png" alt="Multi-Head Attention" width="320">
</p>

```Python
# 继承 nn.Module
class MultiHeadedAttention(nn.Module):
    # 输入是 head 数量， 输入/输出维度，dropout参数
    def __init__(self, h, d_model, dropout = 0.1):
        # 继承超类的初始化
        super(MultiHeadedAttention, self).__init__()
        # 拆分不同的head
        assert d_model % h == 0
        # 初始化 head 数量， 每个 head 内部的维度
        self.d_k = d_model // h
        self.h = h
        
        # 创建 qkv 的线性投影层和最后的输出层
        # self.linear**s**
        # nn.Linear(输入维度，输出维度)
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        
        # 保存 Attention 权重
        self.attn = None
        # Dropout层
        self.dropout = nn.Dropout(p = dropout)
       
    # 不需要传入 dropout，已经在 __init__ 中定义了 self.dropout
    def forward(self, query, key, value, mask = None):
        # 处理mask
        if mask is not None:
            mask = mask.unsqueeze(1)
        # batch 数量
        nbatches = query.size(0)
        
        # qkv 维度拆分
        query, key, value = [
            # torch.matmul() 会将前面的 [b, h] 视为批次维度，所以 h 换到前面去
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]
        
        # attention
        x, self.attn = attention(
            query, key, value, mask = mask, dropout = self.dropout
        )
        # concat
        x = (
            # h 换到后面去和 d_k 在一起合并
            x.transpose(1, 2)
            .contiguous()
            .view(nbatches, -1, self.h * self.d_k)
        )
        
        del query
        del key
        del value
        # 输出层
        
        return self.linears[-1](x)
```

## Position\-wise Feed\-Forward Networks

$$
\mathrm{FFN}(x) = \mathrm{ReLU}(xW_1 + b_1)W_2 + b_2 = \max(0, xW_1 + b_1)W_2 + b_2
$$

```Python
class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout = 0.1):
        super(PositionWiseFeedForward, self).__init__()
        # nn.Linear() 默认 bias=True
        self.w_1 = nn.Linear(d_model, d_ff) # 包含 W1 和 b1
        self.w_2 = nn.Linear(d_ff, d_model) # 包含 W2 和 b2
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))
```

## Embeddings

[词嵌入、word2vec模型](https://www.bilibili.com/video/BV1Km421u7uu?spm_id_from=333.788.videopod.sections&vd_source=1abb51096da19032229c2d43d3ecb138)

[The Illustrated Word2Vec](https://jalammar.github.io/illustrated-word2vec/?utm_source=chatgpt.com)

<p align="center">
  <img src="./pictures/embedding_lookup.jpeg" alt="Embedding Lookup" width="540">
</p>

```Python
class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        # vocab：词表大小
        # d_model：每个 Token 的 Embedding 维度
        super(Embeddings, self).__init__()
        # 创建 Embedding 查找表
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model
    def forward(self, x):
        # x.shape = [b, l]
        # 输入 Token ID
        """
        将 Embedding 向量乘以 sqrt(d_model) 进行缩放
        调整 Token Embedding 的数值尺度，
        与后面要相加的位置编码（Positional Encoding）处于合适的尺度范围
        """
        return self.lut(x) * math.sqrt(self.d_model)
```

## Positional Encoding

$$
\mathrm{PE}_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)
$$

$$
\mathrm{PE}_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)
$$

<p align="center">
  <img src="./pictures/viz_positional_encoding.png" alt="Positional Encoding Visualization" width="640">
</p>

```Python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len = 5000):
        super(PositionalEncoding, self).__init__()
        
        assert d_model % 2 == 0
     
        self.dropout = nn.Dropout(p=dropout)
        
        # 初始化 pe 矩阵
        pe = torch.zeros(max_len, d_model)
        
        # position 序列
        position = torch.arange(0, max_len).unsqueeze(1)
        
        # 批量计算缩放项，先取对数，再取指数
        # exp(-log(10000^(2i/d_model))) = exp(-2i/d_model * log(10000))
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        
        self.register_buffer("pe", pe)
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)].requires_grad_(False)
        return self.dropout(x)
```

### Notes

利用 **Broadcasting（广播机制）**，实现所有位置与所有偶数维度频率缩放项的批量计算。

```Python
# position.shape = [max_len, 1]，列向量
position = torch.arange(0, max_len).unsqueeze(1)

# div_term.shape = [d_model // 2]，一维 Tensor，广播时自动视为行向量
div_term = torch.exp(
    torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
)
```

- position：需要显式增加维度，变成列向量 \[max\_len, 1\]。

- div\_term：一维 Tensor，广播机制会自动在前面补维度，视为 \[1, d\_model // 2\]。

两者相乘：

$$
[\mathrm{max}\rule{0.4em}{0.4pt}\mathrm{len}, 1] \times [1, d_{\text{model}} / 2]
$$

**Broadcasting 从最后一个维度开始对齐，缺少的维度自动补在最前面。**

## LayerNorm and Residual connections

**标准 LayerNorm**

$$
y = \gamma \frac{x - \mu}{\sqrt{\mathrm{Var}(x) + \epsilon}} + \beta
$$

代码实现

$$
y = \gamma \frac{x - \mu}{\sqrt{\mathrm{Var}(x)} + \epsilon} + \beta
$$

**残差连接**

Post\-Norm（原始 Transformer 采用）

$$
\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))
$$

Pre\-Norm（代码实现）

$$
x + \mathrm{Sublayer}(\mathrm{LayerNorm}(x))
$$

```Python
class LayerNorm(nn.Module):
    # 每个 Token 内部，沿特征维度进行 Norm
    def __init__(self, features, eps = 1e-6):
        super(LayerNorm, self).__init__()

        # 可学习的缩放参数 gamma
        # shape = [features]
        self.a_2 = nn.Parameter(torch.ones(features))

        # 可学习的偏移参数 beta
        # shape = [features]
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
    
        # x.shape = [b, l, features]
        mean = x.mean(-1, keepdim = True)
        std = x.std(-1, keepdim = True)

        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2
```

```Python
class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        
        # 传入特征维度
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, sublayer):
        # Pre-Layer Normalization
        return x + self.dropout(sublayer(self.norm(x)))
```

## Encoder

### EncoderLayer

**定义一个 Encoder 层**，内部包含一个 Multi\-Head Self\-Attention 和一个 FFN，以及两组 Pre\-LN \+ 残差连接。

<p align="center">
  <img src="./pictures/encoder_layer.png" alt="Encoder Layer" width="450">
</p>

```Python
class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward

        # 创建两个独立的 SublayerConnection
        # 第一个用于 Self-Attention
        # 第二个用于 FFN
        # clones() 使用深拷贝，两个模块具有独立的参数
        self.sublayer = clones(SublayerConnection(size, dropout), 2)

        # 保存特征维度 d_model
        self.size = size

    def forward(self, x, mask):
        # 第一个子层：Multi-Head Self-Attention
        # Q、K、V 都来自同一个输入 x，因此是 Self-Attention
        # lambda x：将输入同时作为 Query、Key、Value
  
        # SublayerConnection 内部执行：
        # x + Dropout(SelfAttention(LayerNorm(x)))
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))

        # 第二个子层：Position-wise Feed-Forward Network
        # x + Dropout(FFN(LayerNorm(x)))
        return self.sublayer[1](x, self.feed_forward) 
```

#### Note

lambda 用于快速定义一个匿名函数。

```Python
lambda x: self.self_attn(x, x, x, mask)
```

等价于：

```Python
def func(x):
    return self.self_attn(x, x, x, mask)
```

这里的作用是：**将同一个输入 x 同时作为 Q、K、V，封装成一个只接收 x 的函数，方便传给 SublayerConnection 调用。**

如果不使用 lambda，Attention 会在 LayerNorm 之前就执行（得到一个 tensor），而 **SublayerConnection 需要接收一个函数或者模块**

### Encoder

**将多个 EncoderLayer 堆叠起来**，形成完整的 Transformer Encoder。

<p align="center">
  <img src="./pictures/encoder_stack.png" alt="Encoder Stack" width="420">
</p>

$$
\mathrm{Encoder} = \underbrace{\mathrm{EncoderLayer}_1 \rightarrow \mathrm{EncoderLayer}_2 \rightarrow \cdots \rightarrow \mathrm{EncoderLayer}_N}_{N\text{ 个编码层}} \rightarrow \mathrm{LayerNorm}
$$

```Python
class Encoder(nn.Module):
    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        # 将 EncoderLayer 深拷贝 N 份
        # 每一份都是独立的 EncoderLayer
        self.layers = clones(layer, N)

        # Encoder 最后的 LayerNorm
        # layer.size = d_model
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        # 依次执行 N 个 EncoderLayer
        for layer in self.layers:
            x = layer(x, mask)

         # 所有 EncoderLayer 执行完毕后，对最终输出再进行一次 LayerNorm
        return self.norm(x)
```

## Decoder

<p align="center">
  <img src="./pictures/decoder_stack.png" alt="Decoder Stack" width="420">
</p>

```Python
class DecoderLayer(nn.Module):
    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.size = size

        # Decoder 内部的 Masked Self-Attention
        self.self_attn = self_attn

        # Encoder-Decoder Cross-Attention
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        # 三种子层
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        # memory：Encoder 的输出
        # m：使用一个简短的变量名表示 Encoder 输出
        m = memory

        # 第一个子层：Masked Self-Attention
        # tgt_mask：屏蔽未来位置，防止模型看到后续 Token
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))

        # 第二个子层：Encoder-Decoder Cross-Attention
        # src_mask：屏蔽 Encoder 输入中的无效位置
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)

```

```Python
class Decoder(nn.Module):
    def __init__(self, layer, N):
        super(Decoder, self).__init__()

        # 将 DecoderLayer 深拷贝 N 份
        # 每一层具有独立的可学习参数
        self.layers = clones(layer, N)

        # Decoder 最后的 LayerNorm
        # layer.size = d_model
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        # 依次执行 N 个 DecoderLayer
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)

        # 所有 DecoderLayer 执行完毕后进行最终 LayerNorm
        return self.norm(x)

```

## Generator

输出层

<p align="center">
  <img src="./pictures/generator_linear_softmax.png" alt="Generator Output Layer" width="400">
</p>

```Python
class Generator(nn.Module):
    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()

        # 创建线性投影层
        # 输入维度：d_model
        # 输出维度：vocab（目标词表大小）
        # nn.Linear 内部包含可学习的权重 W 和偏置 b
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):

        # x.shape = [b, l, d_model]

        # 线性投影，将 Decoder 的特征维度映射到词表维度
        # self.proj(x).shape = [b, l, vocab]

        # 沿最后一个维度计算 Log Softmax
        # 将词表维度上的分数转换为对数概率
        # 输出 shape = [b, l, vocab]
        return F.log_softmax(self.proj(x), dim = -1)
```

## Transformer

<p align="center">
  <img src="./pictures/transformer_architecture.png" alt="Transformer Architecture" width="420">
</p>

<p align="center">
  <img src="./pictures/encoder_decoder_overview.png" alt="Encoder-Decoder Overview" width="620">
</p>

```Python
class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super(EncoderDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

        # Encoder 输入端的 Embedding + Positional Encoding
        self.src_embed = src_embed

         # Decoder 输入端的 Embedding + Positional Encoding
        self.tgt_embed = tgt_embed

        # 最终输出层，将 Decoder 输出映射到词表
        self.generator = generator

    def forward(self, src, tgt, src_mask, tgt_mask):
        # 先执行 Encoder，得到 Encoder 输出 memory
        # 再将 memory 传给 Decoder
        return self.decode(
            self.encode(src, src_mask), 
            src_mask, tgt, tgt_mask
        )

    def encode(self, src, src_mask):
        # Encoder 输入：
        # Token ID -> Embedding -> Positional Encoding
        # 再经过 Encoder
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        # Decoder 输入：
        # Token ID -> Embedding -> Positional Encoding
        # 再结合 Encoder 输出 memory 进行解码
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

def make_model(
        src_vocab, tgt_vocab, N = 6, d_model = 512, d_ff = 2048, h = 8, dropout = 0.1
):
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionWiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)

    model = EncoderDecoder(
        # Encoder：由 N 个 EncoderLayer 堆叠而成
        # 每个 EncoderLayer 使用独立的 Attention 和 FFN
        Encoder(
            EncoderLayer(d_model, c(attn), c(ff), dropout), N
        ),

        # Decoder：由 N 个 DecoderLayer 堆叠而成
        # 分别包含 Self-Attention、Cross-Attention 和 FFN
        Decoder(
            DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N
        ),

        # Encoder 输入端
        # Embedding + Positional Encoding
        # c(position) Encoder 和 Decoder 都从 position 那里复制一份过来
        nn.Sequential(Embeddings(d_model, src_vocab), c(position)),

        # Decoder 输入端
        # Embedding + Positional Encoding
        nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),

        # Generator：将 Decoder 输出映射到目标词表
        Generator(d_model, tgt_vocab),
    )

    # 初始化模型参数
    for p in model.parameters():
        # 只对维度大于 1 的参数进行初始化
        # 主要包括 Linear 和 Embedding 的权重矩阵
       
        if p.dim() > 1:
            # 使用 Xavier Uniform 初始化
            nn.init.xavier_uniform_(p)

    # 返回完整 Transformer 模型
    return model
```

# Data

<p align="center">
  <img src="./pictures/dataloader_pipeline.png" alt="DataLoader Pipeline" width="520">
</p>

## Tokenizer

```Python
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
                    [sys.executable, "-m", "spacy", "download", "en_core_web_sm"],
                    check=True
        )
        spacy_en = spacy.load("en_core_web_sm")
    return spacy_de, spacy_en
```

```Python
def tokenize(text, tokenizer):
    # 文本分词
    # text = "I love machine learning."
    # ["I", "love", "machine", "learning", "."]
    return [tok.text for tok in tokenizer.tokenizer(text)]
```

```Python
def yield_tokens(data_iter, tokenizer, index):
    # 遍历数据集并生成 Token
    for from_to_tuple in data_iter:

        # index：指定提取哪种语言
        # 0：德语，1：英语
        # tokenizer()：对提取出的文本进行分词
        # yield：逐次返回 Token 列表，生成一个生成器
        yield tokenizer(from_to_tuple[index])
```

```Python
from collections import Counter
from datasets import load_dataset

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
```

```Python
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
```

## DataLoader

[Datasets \& DataLoaders](https://pytorch-cn.com/tutorials/beginner/basics/data_tutorial.html?utm_source=chatgpt.com)

```Python
import torch
from torch.nn.functional import pad
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .tokenizer import tokenize, load_multi30k

def collate_batch(
        batch,  # 一个 Batch 的原始数据，每条数据包含 (src_text, tgt_text)
        src_pipeline,         # Source 的分词函数
        tgt_pipeline,      # Target 的分词函数
        src_vocab,
        tgt_vocab,
        device,
        max_padding = 128,        # 统一填充后的序列长度
        pad_id = 2, # Padding Token 对应的 ID
):
    """
        数据整理函数
        将一批原始文本转换成 Token ID，
        添加起始和结束 Token，
        通过 Padding 将所有序列补齐到相同长度组成 Tensor
    """
    # 创建起始 Token（BOS）
    # <s> 对应的 Token ID = 0
    bs_id = torch.tensor([0], device = device)

    # 创建结束 Token（EOS）
    # </s> 对应的 Token ID = 1
    eos_id = torch.tensor([1], device=device)

    # 分别保存处理后的 Source 和 Target 序列
    src_list, tgt_list = [], []

    # 遍历 Batch 中的每一组源语言和目标语言文本
    for(_src, _tgt) in batch:
        processed_src = torch.cat(
            [   
                # 添加 BOS
                bs_id, 

                # src_pipeline(_src)：对原始文本进行分词
                # src_vocab(...)：将 Token 转换为 Token ID
                # torch.tensor(...)：转换为 Tensor
                # dtype=torch.int64：指定数据类型为整数 
                torch.tensor(
                    src_vocab(src_pipeline(_src)),
                    dtype = torch.int64,
                    device = device,
                ),

                # 在序列末尾添加 EOS
                eos_id,

            ],
            0, # 沿第 0 维拼接
        )

        processed_tgt = torch.cat(
            [
                # 添加 BOS
                bs_id,
                # 分词并转换为 Token ID
                torch.tensor(
                    tgt_vocab(tgt_pipeline(_tgt)),
                    dtype=torch.int64,
                    device=device,
                ),
                # 添加 EOS
                eos_id,
            ],
            0,
        )

        # 将 Source 序列 Padding 到统一长度
        src_list.append(
            pad(
                processed_src,       
                # (左侧填充数量, 右侧填充数量)
                # 左侧不填充，右侧填充 max_padding - 当前序列长度
                (0, max_padding - len(processed_src)), 
                value = pad_id,
            )
        )
        

        # 将 Target 序列 Padding 到统一长度
        tgt_list.append(
            pad(
                processed_tgt,
                (0, max_padding - len(processed_tgt)),
                value=pad_id,
            )
        )

    # 将列表中的多个序列堆叠成一个 Tensor
    # src.shape = [batch_size, max_padding]
    src = torch.stack(src_list)

    # tgt.shape = [batch_size, max_padding]
    tgt = torch.stack(tgt_list)

    # 返回 Source 和 Target
    return (src, tgt)

def create_dataloaders(
        device,
        vocab_src,
        vocab_tgt,
        spacy_de,
        spacy_en,
        batch_size = 12000,
        max_padding = 128,
        is_distributed = True,
):
    # 封装德语分词函数
    def tokenize_de(text):
        return tokenize(text, spacy_de)

    # 封装英语分词函数
    def tokenize_en(text):
        return tokenize(text, spacy_en)

    # 定义 collate_fn，交给 DataLoader 调用
    # 将一批原始文本转换成 Token ID，并进行 Padding
    def collate_fn(batch):
        return collate_batch(
            batch,
            tokenize_de,
            tokenize_en,
            vocab_src,
            vocab_tgt,
            device,
            max_padding = max_padding,
            # 获取 <blank> 对应的 Token ID
            pad_id = vocab_src.get_stoi()["<blank>"],
        )

    # 加载 Multi30k 英德翻译数据集（返回列表形式的 Map-style 数据集）
    train_iter_map, valid_iter_map, _ = load_multi30k()

    # 根据是否使用分布式训练，创建训练集采样器
    # DistributedSampler：将数据集分配给不同的训练进程
    # 如果不使用分布式训练，则 sampler = None
    train_sampler = (
        DistributedSampler(train_iter_map) if is_distributed else None
    )

    valid_sampler = (
        DistributedSampler(valid_iter_map) if is_distributed else None
    )

    train_dataloader = DataLoader(
        train_iter_map,
        batch_size = batch_size,

        # 没有使用 DistributedSampler 时，由 DataLoader 负责打乱数据
        shuffle = (train_sampler is None),

        # 指定训练集采样器
        sampler = train_sampler,

        # 指定数据整理函数
        collate_fn = collate_fn,
    )

    valid_dataloader = DataLoader(
        valid_iter_map,
        batch_size=batch_size,
        shuffle = (valid_sampler is None),
        sampler = valid_sampler,
        collate_fn = collate_fn,
    )

    return train_dataloader, valid_dataloader
```

## DataSet

- 一批**随机生成的 Token ID 序列**，没有真实的单词或句子。

- Transformer 要学习的任务是：输入什么序列，就输出什么序列（Copy Task）。

- 英语德语的数据集在构建词表那里已经加载了所以这里没写

```Python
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
```

# Training

## Loss

### Label Smoothing 

> 传统的 One\-Hot 标签要求将正确类别的概率预测为 1，其他类别预测为 0。
> 
> **Label Smoothing** 是一种正则化技术，通过引入平滑系数 `smoothing`（记为 ε），将原本 One\-Hot 标签中正确类别的目标概率从 1 降低为 `1 - smoothing`，并将剩余概率分配给其他类别（转换为平滑的概率分布），降低模型过度自信的倾向。
> 
> **smoothing（平滑系数）**：表示从正确类别原本的概率 1 中拿出多少概率，分配给其他类别。
> 
> **confidence（正确类别的目标概率）**：
> 
> $$
> \mathrm{confidence} = 1 - \mathrm{smoothing} = 1 - \epsilon
> $$
> 
> 

#### 举例

词表

|**Token**|**ID**|
|---|---|
|\<s\>|0|
|\</s\>|1|
|\<blank\>（PAD）|2|
|\<unk\>|3|
|I|4|
|like|5|

```Python
size = 6
padding_idx = 2
smoothing = 0.1
confidence = 0.9
```

模型需要预测 3 个 Token，正确答案是：

target = torch\.tensor\(\[4, 2, 5\]\)

- 位置 0：正确答案是 I（ID=4）。

- 位置 1：是 PAD（ID=2）。

- 位置 2：正确答案是 like（ID=5）。

**模型预测矩阵 x**

假设 Transformer 经过 Generator 后，输出下面的对数概率矩阵：

$$
x = \begin{bmatrix}
-2.0 & -1.2 & -3.0 & -2.1 & -0.3 & -2.5 \\
-1.4 & -2.2 & -0.1 & -2.5 & -2.0 & -2.3 \\
-1.8 & -1.5 & -3.1 & -2.2 & -2.0 & -0.4
\end{bmatrix}
$$

- 行：3 个待预测位置。

- 列：词表中的 6 个 Token。

- 数值：模型预测的 Log Probability。

**执行 Label Smoothing**

构造的 true\_dist即，希望模型学习的目标分布。

**第一步：初始化所有类别的概率**

```Python
true_dist = x.detach().clone()
true_dist.fill_(self.smoothing / (self.size - 2))
```

计算：

$$
\frac{0.1}{6 - 2} = 0.025
$$

所有元素都被覆盖成 0\.025：

$$
\mathrm{true}\rule{0.4em}{0.4pt}\mathrm{dist} = \begin{bmatrix}
.025 & .025 & .025 & .025 & .025 & .025 \\
.025 & .025 & .025 & .025 & .025 & .025 \\
.025 & .025 & .025 & .025 & .025 & .025
\end{bmatrix}
$$

注意：原来 x 中的预测数值已经被覆盖了。

**第二步：将正确类别的概率设置为 0\.9**

```Python
true_dist.scatter_(
    1,
    target.unsqueeze(1),
    self.confidence
)
```

target = \[4, 2, 5\]，因此：

- 第 0 行第 4 列设置为 0\.9。

- 第 1 行第 2 列设置为 0\.9。

- 第 2 行第 5 列设置为 0\.9。

得到：

$$
\begin{bmatrix}
.025 & .025 & .025 & .025 & \boxed{.9} & .025 \\
.025 & .025 & \boxed{.9} & .025 & .025 & .025 \\
.025 & .025 & .025 & .025 & .025 & \boxed{.9}
\end{bmatrix}
$$

**第三步：清零 PAD 对应的整列**

```Python
true_dist[:, self.padding_idx] = 0
```

`padding_idx=2`，所以将第 2 列全部清零：

$$
\begin{bmatrix}
.025 & .025 & \boxed{0} & .025 & .9 & .025 \\
.025 & .025 & \boxed{0} & .025 & .025 & .025 \\
.025 & .025 & \boxed{0} & .025 & .025 & .9
\end{bmatrix}
$$

**第四步：清零 Target 为 PAD 的整行**

```Python
mask = torch.nonzero(target == self.padding_idx)
```

target = \[4, 2, 5\]，mask = \[\[1\]\]，表示第 1 行对应的 Target 是 PAD，将第 1 行全部清零。

```Python
true_dist.index_fill_(0, mask.squeeze(1), 0.0)
```

**Label Smoothing 输出的 true\_dist**

列为 Token ID，行为预测位置

|**位置**|**ID 0 \<s\>**|**ID 1 \</s\>**|**ID 2 PAD**|**ID 3 \<unk\>**|**ID 4 I**|**ID 5 like**|
|---|---|---|---|---|---|---|
|0 target: I|0\.025|0\.025|0|0\.025|**0\.9**|0\.025|
|1 target: PAD|0|0|0|0|0|0|
|2 target: like|0\.025|0\.025|0|0\.025|0\.025|**0\.9**|

**计算 Loss**

```Python
return self.criterion(x, true_dist.clone().detach())
```

- x：模型实际预测的 Log Probability。

- true\_dist：经过 Label Smoothing 构造的目标概率分布。

- criterion：KLDivLoss。

比较模型预测分布和目标分布，计算 KL 散度。

<p align="center">
  <img src="./pictures/viz_label_smoothing.png" alt="Label Smoothing Visualization" width="700">
</p>

### Loss 实现

```Python
import torch
import torch.nn as nn

class LabelSmoothing(nn.Module):
    "Implement label smoothing."

    def __init__(self, size, padding_idx, smoothing=0.0):
        super(LabelSmoothing, self).__init__()

        # 使用 KL 散度计算预测概率分布与目标概率分布之间的差异
        # reduction="sum"：对所有元素的 Loss 求和
        self.criterion = nn.KLDivLoss(reduction="sum")

        # Padding Token 对应的 ID
        self.padding_idx = padding_idx

        # 正确类别的目标概率
        # 例如 smoothing=0.1，则 confidence=0.9
        self.confidence = 1.0 - smoothing

        # 标签平滑系数
        self.smoothing = smoothing

        # 词表大小
        self.size = size

        # 保存平滑后的目标概率分布，主要用于观察
        self.true_dist = None

    def forward(self, x, target):
        # 检查预测结果的词表维度是否与词表大小一致
        # x.shape = [batch_size, vocab_size]·
        assert x.size(1) == self.size

        # 复制预测结果的 Tensor，作为目标分布的初始化容器
        true_dist = x.detach().clone()

        # 将所有类别的概率初始化为平滑分配的概率
        # 每个非目标、非 Padding 类别分配 smoothing / (size - 2)，即减去两种类别
        true_dist.fill_(self.smoothing / (self.size - 2))

        # 将正确类别对应的概率设置为 confidence
        # target.shape = [batch_size] - unsqueeze(1)-> = [batch_size, 1]
        # scatter_：根据 target 指定的位置填入 confidence
        true_dist.scatter_(1, target.unsqueeze(1), self.confidence)

        # 将 Padding 类别对应列的概率设置为 0
        true_dist[:, self.padding_idx] = 0

        # 找到目标序列中属于 Padding Token 的位置
        mask = torch.nonzero(target == self.padding_idx)

        # 如果存在 Padding Token
        if mask.numel() > 0:
            # 将对应位置的整行目标概率分布置为 0
            true_dist.index_fill_(0, mask.squeeze(1), 0.0)
         # 保存平滑后的目标概率分布
        self.true_dist = true_dist

        # 计算预测分布 x 与目标分布 true_dist 之间的 KL 散度
        return self.criterion(x, true_dist.clone().detach())

class SimpleLossCompute:
    def __init__(self, generator, criterion):
        # Generator：将 Decoder 输出映射到词表概率分布
        self.generator = generator

        # criterion：损失函数，这里传入 LabelSmoothing
        self.criterion = criterion

    def __call__(self, x, y, norm):
        # 将 Decoder 输出经过 Generator
        # x.shape: [batch_size, seq_len, vocab_size]
        x = self.generator(x)
        sloss = (
            self.criterion(
                # 将预测结果展平
                # [batch_size, seq_len, vocab_size]
                # -> [batch_size * seq_len, vocab_size]
                x.contiguous().view(-1, x.size(-1)), 
                y.contiguous().view(-1)
            )
            # 除以有效 Token 数量，得到归一化 Loss
            / norm
        )
        
        # sloss.detach() * norm：未归一化的 Loss，用于统计
        # sloss：归一化后的 Loss，用于反向传播
        return sloss.detach() * norm, sloss
```

## Mask

**第一步：**

```Python
torch.ones(attn_shape)
```

全 1 矩阵

**第二步：**

```Python
torch.triu(torch.ones(attn_shape), diagonal=1)
```

取主对角线以上的部分（不包括主对角线），其余位置置零：

**第三步：**

```Python
subsequent_mask == 0
```

将矩阵中等于 0 的位置变成 True，等于 1 的位置变成 False：

$$
\begin{bmatrix}
1 & 1 & 1 & 1 \\
1 & 1 & 1 & 1 \\
1 & 1 & 1 & 1 \\
1 & 1 & 1 & 1
\end{bmatrix}
\rightarrow
\begin{bmatrix}
0 & 1 & 1 & 1 \\
0 & 0 & 1 & 1 \\
0 & 0 & 0 & 1 \\
0 & 0 & 0 & 0
\end{bmatrix}
\rightarrow
\begin{bmatrix}
T & F & F & F \\
T & T & F & F \\
T & T & T & F \\
T & T & T & T
\end{bmatrix}
$$

<p align="center">
  <img src="./pictures/viz_decoder_masks.png" alt="Decoder Masks Visualization" width="700">
</p>

```Python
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
```

## Optimizer

实现 **Transformer 的动态学习率调整策略（Learning Rate Schedule）**，也就是根据训练步数动态计算当前应该使用的学习率。

$$
\mathrm{lr} = d_{\text{model}}^{-0.5} \cdot \min\left(\mathrm{step}^{-0.5},\ \mathrm{step} \cdot \mathrm{warmup}^{-1.5}\right) \cdot \mathrm{factor}
$$

**Transformer 使用先线性 Warmup、再按步数平方根倒数衰减的动态学习率策略。**

$$
\mathrm{lr} \propto \begin{cases}
\mathrm{step}, & \mathrm{step} \leq \mathrm{warmup} \\
1 / \sqrt{\mathrm{step}}, & \mathrm{step} > \mathrm{warmup}
\end{cases}
$$

**阶段一：Warmup**

- 学习率线性增加。

- 逐渐增大学习率，避免训练初期更新过大。

**阶段二：Decay**

- 学习率随训练步数的平方根倒数衰减：

$$
\mathrm{lr} \propto \frac{1}{\sqrt{\mathrm{step}}}
$$

- 随训练进行逐渐减小学习率。

<p align="center">
  <img src="./pictures/viz_lr_schedule.png" alt="Noam Learning Rate Schedule" width="600">
</p>

```Python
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
```

## Trainer

```Python
import time
import torch
from dataclasses import dataclass

# 记录训练过程中的状态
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
```

# Inference

## Decoding

贪心解码，每次都选概率最大的

```Python
import torch
from training.mask import subsequent_mask

def greedy_decode(model, src, src_mask, max_len, start_symbol):
    memory = model.encode(src, src_mask)

    # 初始化 Decoder 输入序列
    # 创建形状为 [1, 1] 的 Tensor，并填入起始 Token（BOS）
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
```

## Translate

```Python
import torch

from training.mask import Batch
from data.dataloader import create_dataloaders
from data.tokenizer import load_tokenizers, load_vocab
from inference.decoding import greedy_decode
from models import make_model

def check_outputs(
    valid_dataloader,
    model,
    vocab_src,
    vocab_tgt,
    n_examples=15,
    pad_idx=2,
    eos_string="</s>",
):
    results = [()] * n_examples

    # 创建一个 Iterator，依次获取不同的 Batch
    valid_iter = iter(valid_dataloader)

    for idx in range(n_examples):
        print("\nExample %d ========\n" % idx)

        b = next(valid_iter)
        rb = Batch(b[0], b[1], pad_idx)

        # 获取 Source 和 Target 对应的 Token
        src_tokens = [
            vocab_src.get_itos()[x] for x in rb.src[0] if x != pad_idx
        ]
        tgt_tokens = [
            vocab_tgt.get_itos()[x] for x in rb.tgt[0] if x != pad_idx
        ]

        print(
            "Source Text (Input)        : "
            + " ".join(src_tokens).replace("\n", "")
        )
        print(
            "Target Text (Ground Truth) : "
            + " ".join(tgt_tokens).replace("\n", "")
        )

        # 使用 Greedy Decoding 生成翻译结果
        model_out = greedy_decode(
            model, rb.src, rb.src_mask, 72, 0
        )[0]

        # 将 Token ID 转换回 Token，并截取 EOS 之前的内容
        model_txt = (
            " ".join(
                [vocab_tgt.get_itos()[x] for x in model_out if x != pad_idx]
            ).split(eos_string, 1)[0]
            + eos_string
        )

        print("Model Output               : " + model_txt.replace("\n", ""))

        results[idx] = (rb, src_tokens, tgt_tokens, model_out, model_txt)

    return results

def run_model_example(n_examples=5):

    print("Preparing Data ...")

    # 加载英语和德语分词器
    spacy_de, spacy_en = load_tokenizers()

    # 加载英语和德语词表
    vocab_src, vocab_tgt = load_vocab(spacy_de, spacy_en)

    # 创建验证集 DataLoader
    _, valid_dataloader = create_dataloaders(
        torch.device("cpu"),
        vocab_src,
        vocab_tgt,
        spacy_de,
        spacy_en,
        batch_size=1,
        is_distributed=False,
    )

    print("Loading Trained Model ...")

    # 创建 Transformer 模型
    model = make_model(len(vocab_src), len(vocab_tgt), N=6)

    # 加载训练好的模型权重
    model.load_state_dict(
        torch.load(
            "multi30k_model_final.pt",
            map_location=torch.device("cpu")
        )
    )

    # 切换到评估模式
    model.eval()

    print("Checking Model Outputs:")

    # 检查模型在验证集上的翻译结果
    example_data = check_outputs(
        valid_dataloader,
        model,
        vocab_src,
        vocab_tgt,
        n_examples=n_examples,
    )

    return model, example_data
```

# **训练入口**

```Python
import argparse
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from os.path import exists
from torch.optim.lr_scheduler import LambdaLR
from torch.nn.parallel import DistributedDataParallel as DDP

from data.tokenizer import load_tokenizers, load_vocab
from data.dataloader import create_dataloaders

from training.mask import Batch
from training.loss import LabelSmoothing, SimpleLossCompute
from training.optimizer import rate
from training.trainer import TrainState, run_epoch

from models.transformer import make_model


def get_device(gpu=0):
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def empty_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def init_wandb(config):
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "wandb 未安装，请先运行 'pip install wandb' 并执行 'wandb login'。"
        ) from exc

    return wandb.init(
        project=config.get("wandb_project", "transformer-from-scratch"),
        name=config.get("wandb_run_name"),
        config=config,
    )


def train_worker(
    gpu,
    ngpus_per_node,
    vocab_src,
    vocab_tgt,
    spacy_de,
    spacy_en,
    config,
    is_distributed=False,
):
    device = get_device(gpu)
    print(f"Train worker process using device: {device} for training", flush=True)
    if device.type == "cuda":
        torch.cuda.set_device(gpu)

    pad_idx = vocab_tgt["<blank>"]
    d_model = 512
    model = make_model(len(vocab_src), len(vocab_tgt), N=6).to(device)
    module = model
    is_main_process = True

    if is_distributed:
        dist.init_process_group(
            "nccl", init_method="env://", rank=gpu, world_size=ngpus_per_node
        )
        model = DDP(model, device_ids=[gpu])
        module = model.module
        is_main_process = gpu == 0

    wandb_run = None
    if config.get("use_wandb", False) and is_main_process:
        wandb_run = init_wandb(config)

    criterion = LabelSmoothing(
        size=len(vocab_tgt), padding_idx=pad_idx, smoothing=0.1
    ).to(device)

    train_dataloader, valid_dataloader = create_dataloaders(
        device,
        vocab_src,
        vocab_tgt,
        spacy_de,
        spacy_en,
        batch_size=config["batch_size"] // ngpus_per_node,
        max_padding=config["max_padding"],
        is_distributed=is_distributed,
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["base_lr"], betas=(0.9, 0.98), eps=1e-9
    )
    lr_scheduler = LambdaLR(
        optimizer=optimizer,
        lr_lambda=lambda step: rate(
            step, d_model, factor=1, warmup=config["warmup"]
        ),
    )
    train_state = TrainState()

    for epoch in range(config["num_epochs"]):
        if is_distributed:
            train_dataloader.sampler.set_epoch(epoch)
            valid_dataloader.sampler.set_epoch(epoch)

        model.train()
        print(f"[{device}] Epoch {epoch} Training ====", flush=True)
        train_loss, train_state = run_epoch(
            (Batch(b[0], b[1], pad_idx) for b in train_dataloader),
            model,
            SimpleLossCompute(module.generator, criterion),
            optimizer,
            lr_scheduler,
            mode="train+log",
            accum_iter=config["accum_iter"],
            train_state=train_state,
            wandb_run=wandb_run,
        )

        if is_main_process:
            file_path = "%s%.2d.pt" % (config["file_prefix"], epoch)
            torch.save(module.state_dict(), file_path)
        empty_cache(device)

        print(f"[{device}] Epoch {epoch} Validation ====", flush=True)
        model.eval()
        valid_loss, _ = run_epoch(
            (Batch(b[0], b[1], pad_idx) for b in valid_dataloader),
            model,
            SimpleLossCompute(module.generator, criterion),
            optimizer,
            lr_scheduler,
            mode="eval",
        )

        print(valid_loss)
        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch + 1,
                    "train/epoch_loss": float(train_loss),
                    "val/epoch_loss": float(valid_loss),
                },
                step=train_state.accum_step,
            )
        empty_cache(device)

    if is_main_process:
        file_path = "%sfinal.pt" % config["file_prefix"]
        torch.save(module.state_dict(), file_path)
    if wandb_run is not None:
        wandb_run.finish()
    # 销毁分布式进程组
    if is_distributed:
        dist.destroy_process_group()


def train_distributed_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config):
    if not torch.cuda.is_available():
        raise RuntimeError("Distributed training with NCCL requires CUDA GPUs.")
    ngpus = torch.cuda.device_count()
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12356"
    print(f"Number of GPUs detected: {ngpus}")
    print("Spawning training processes ...")
    mp.spawn(
        train_worker,
        nprocs=ngpus,
        args=(ngpus, vocab_src, vocab_tgt, spacy_de, spacy_en, config, True),
    )


def train_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config):
    if config["distributed"]:
        train_distributed_model(
            vocab_src, vocab_tgt, spacy_de, spacy_en, config
        )
    else:
        train_worker(
            0, 1, vocab_src, vocab_tgt, spacy_de, spacy_en, config, False
        )


def load_trained_model(
    use_wandb=False,
    wandb_project="transformer-from-scratch",
    wandb_run_name=None,
    num_epochs=8,
    batch_size=32,
):
    # 训练配置
    config = {
        "batch_size": batch_size,
        "distributed": False,
        "num_epochs": num_epochs,
        "accum_iter": 1,
        "base_lr": 1.0,
        "max_padding": 72,
        "warmup": 3000,
        "file_prefix": "multi30k_model_",
        "use_wandb": use_wandb,
        "wandb_project": wandb_project,
        "wandb_run_name": wandb_run_name,
    }

    # 模型权重文件路径
    model_path = "multi30k_model_final.pt"

    # 加载分词器
    spacy_de, spacy_en = load_tokenizers()

    # 加载词表
    vocab_src, vocab_tgt = load_vocab(spacy_de, spacy_en)

    # 如果模型权重不存在，则启动训练
    if not exists(model_path):
        train_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config)

    # 创建 Transformer 模型
    model = make_model(len(vocab_src), len(vocab_tgt), N=6)

    # 加载模型权重
    model.load_state_dict(
        torch.load(model_path, map_location="cpu")
    )

    # 切换到评估模式
    model.eval()

    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Train or load the Multi30k Transformer model.")
    parser.add_argument(
        "--use-wandb",
        action="store_true",
        help="Enable Weights & Biases live training tracking (default: disabled)",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="transformer-from-scratch",
        help="Weights & Biases project name (default: transformer-from-scratch)",
    )
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="Optional Weights & Biases run display name",
    )
    parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs (default: 8)")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size (default: 32)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = load_trained_model(
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
    )
```

# 可视化模块

参考 *The Annotated Transformer*，项目在 `visualization/` 包与根目录脚本中提供了核心机制可视化与注意力权重分析工具，用于直观观察 Transformer 内部各组件的数值规律与对齐行为。

1. 核心机制可视化（`visualization/mechanism_plots.py`）

- **因果掩码与联合掩码（`plot_subsequent_mask`）**：对比纯下三角因果掩码 `subsequent_mask` 与 `Batch.make_std_mask` 生成的联合掩码矩阵，展示解码器如何在并行训练中同时屏蔽未来位置与末尾 `<pad>` 位置。
- **正弦位置编码（`plot_positional_encoding`）**：绘制不同特征维度随序列位置变化的正弦与余弦波形，以及完整的二维位置编码矩阵热力图，展示低维高频振荡到高维低频变化的几何波长分布。
- **Noam 学习率调度（`plot_lr_schedule`）**：对比不同模型维度与预热步数配置下的学习率变化曲线，直观展示前 `warmup` 步的线性增长阶段与后续按步数逆平方根衰减的阶段。
- **标签平滑正则化（`plot_label_smoothing`）**：展示 `LabelSmoothing` 生成的平滑目标概率分布矩阵（含 `<blank>` 类别置零与 Padding 行整行屏蔽），并绘制预测置信度持续升高时 KL 散度损失的回升曲线，说明标签平滑抑制模型过度自信的机制。

2. 多头注意力可视化与复制任务（`visualization/attention_viz.py` & `run_copy_task.py`）

`MultiHeadedAttention` 在前向传播时会将归一化后的注意力权重保存在 `self.attn` 属性中。`visualization/attention_viz.py` 在评估模式下提取指定层的注意力张量并绘制多头网格热力图。以合成复制任务（`python run_copy_task.py`）训练收敛后的模型为例：

<p align="center">
  <img src="./pictures/viz_copy_task_loss.png" alt="Copy Task Training Loss" width="560">
</p>

- **Encoder Self-Attention（`viz_encoder_self`）**：展示源序列各位置之间的上下文交互权重；

<p align="center">
  <img src="./pictures/viz_copy_encoder_self_attn.png" alt="Copy Task Encoder Self-Attention" width="720">
</p>

- **Decoder Masked Self-Attention（`viz_decoder_self`）**：展示目标序列内部的下三角自回归依赖结构；

<p align="center">
  <img src="./pictures/viz_copy_decoder_self_attn.png" alt="Copy Task Decoder Masked Self-Attention" width="720">
</p>

- **Decoder-Encoder Cross-Attention（`viz_decoder_src`）**：展示解码器在每个预测步对源序列对应位置的对齐权重。在合成复制任务训练收敛后，交叉注意力热力图会呈现出清晰的逐位对角线对齐结构。

<p align="center">
  <img src="./pictures/viz_copy_cross_attn.png" alt="Copy Task Cross-Attention" width="720">
</p>

常用命令行参数示例：

```bash
# 生成全部机制图表与 Copy Task 注意力图
python run_visualizations.py --mode all --output-dir outputs/visualizations

# 仅生成单类机制图（可选：mask / pe / lr / ls / copy_attn / translation_attn）
python run_visualizations.py --mode pe

# 训练完 Multi30k 模型后，可视化真实德英翻译样本的多头注意力
python run_visualizations.py --mode translation_attn --checkpoint multi30k_model_final.pt
```

# 参考资料

[代码实现：The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)

[论文图解：The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)



