# transformer.py
import torch
import torch.nn as nn
import math
from attention import MultiHeadAttention

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x


## FEED FORWARD BLOCK
"""
The FeedForward network applies a nonlinear transformation independently to each token. 
FFN(x)=W2​ReLU(W1​x)
Each 
"""
class FeedForward(nn.Module):
    def __init__(self, d_model=256, d_ff=1024, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))

## ENCODER BLOCK
"""
This block Transforms source article into contextual representation.

It implements:

Z=LayerNorm(X+MultiHead(X,X,X))
Output=LayerNorm(Z+FFN(Z))

Step 1: Self-Attention, Q = K = V = x

Each token attends to all tokens Bidirectional (no causal restriction). Each word looks at every other word to gather context.This produces contextual embeddings.

Step 2: Residual Connection + LayerNorm

Add original input (residual). Normalize. Stabilize gradients. Preserve original signal

Residual connections prevent vanishing gradients and enable deep stacking.

Step 3: FeedForward
Each token’s features are refined. Nonlinear capacity added. Another residual + normalization

Stack 4 of these → deep contextualization.
"""

class EncoderLayer(nn.Module):
    def __init__(self, d_model=256, num_heads=8, d_ff=1024, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x2 = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(x2))
        x2 = self.ff(x)
        x = self.norm2(x + self.dropout(x2))
        return x

## DECODER BLOCK:
"""
This block Generates summary token-by-token: Looks at previously generated tokens, Looks at encoder representation and Predicts next token

Step 1: Masked Self-Attention

Difference from encoder: Uses causal mask, Cannot see future tokens
When generating token at position t, it can only attend to positions ≤ t. This prevents cheating during training.

Step 2: Cross-Attention

Query = decoder states, Key = encoder output, Value = encoder output
The decoder looks at the encoded source sequence to decide what to generate.
Decoder token “loan”, Attends to relevant parts of source article. This is the bridge between input and output.

Step 3: FeedForward

Nonlinear transformation. Feature refinement. Residual + normalization
"""

class DecoderLayer(nn.Module):
    def __init__(self, d_model=256, num_heads=8, d_ff=1024, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask=None, tgt_mask=None):
        x2 = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(x2))
        x2 = self.cross_attn(x, enc_out, enc_out, src_mask)
        x = self.norm2(x + self.dropout(x2))
        x2 = self.ff(x)
        x = self.norm3(x + self.dropout(x2))
        return x

class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_layers=4, n_heads=8, d_ff=1024, dropout=0.1, max_len=512):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len)
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, src, src_mask=None):
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x

    def decode(self, tgt, enc_out, src_mask=None, tgt_mask=None):
        x = self.embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        for layer in self.decoder_layers:
            x = layer(x, enc_out, src_mask, tgt_mask)
        return x

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc_out = self.encode(src, src_mask)
        dec_out = self.decode(tgt, enc_out, src_mask, tgt_mask)
        return self.fc_out(dec_out)