import torch
from torch import nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_len=1000):
        super(PositionalEncoding, self).__init__()
        positional_encodings = torch.zeros(max_seq_len, d_model)
        positions = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        positional_encodings[:, 0::2] = torch.sin(positions * div_term)
        positional_encodings[:, 1::2] = torch.cos(positions * div_term)
        self.register_buffer('positional_encodings', positional_encodings.unsqueeze(0))

    def forward(self, x):
        return x + self.positional_encodings[:, :x.size(1), :]

class TransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, batch_first=True, need_pe=False, dropout=0, forward_expansion=4):
        super(TransformerBlock, self).__init__()
        self.need_pe = need_pe
        self.attention = nn.MultiheadAttention(embed_size, heads, dropout=dropout, batch_first=batch_first)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.pe = PositionalEncoding(embed_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(inplace=True),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, kv, mask=None):
        if self.need_pe:
            query = self.pe(query)
            kv = self.pe(kv)
        attention = self.attention(query, kv, kv, attn_mask=mask)[0]
        x = self.dropout(self.norm1(attention + query))
        forward = self.feed_forward(x)
        out = self.dropout(self.norm2(forward + x))
        return out