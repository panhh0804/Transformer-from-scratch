import torch.nn as nn

class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout = 0.1):
        super(PositionWiseFeedForward, self).__init__()
        # nn.Linear() 默认 bias=True 
        self.w_1 = nn.Linear(d_model, d_ff) # 包含 W1 和 b1
        self.w_2 = nn.Linear(d_ff, d_model) # 包含 W2 和 b2
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))
