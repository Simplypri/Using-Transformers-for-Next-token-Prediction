# attention.py

"""
Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V
"""

import torch
import torch.nn as nn
import math

class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q, K, V, mask=None):
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2,-1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))  # mask=True positions will be -inf
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V)
        return out, attn
"""
# Initialize module
attention = ScaledDotProductAttention(dropout=0.0)  # disable dropout for testing

# Fake data
batch_size = 2
heads = 4
seq_len = 5
d_k = 8

Q = torch.randn(batch_size, heads, seq_len, d_k)
K = torch.randn(batch_size, heads, seq_len, d_k)
V = torch.randn(batch_size, heads, seq_len, d_k)

output, attn = attention(Q, K, V)

print("Output shape:", output.shape)
print("Attention shape:", attn.shape)

In this test setup, the variables batch_size = 2, heads = 4, seq_len = 5, and d_k = 8 define the geometric structure of the tensors flowing through scaled 
dot-product attention. The batch_size represents how many independent sequences are processed in parallel—in this case, two separate inputs are being computed simultaneously. 
The heads dimension refers to the number of attention heads, meaning the model computes four separate attention mechanisms in parallel, each learning different relational patterns 
between tokens. The seq_len specifies the number of tokens in each sequence; here, each input contains five tokens, so attention will compute relationships across all five tokens. 
Finally, d_k is the dimensionality of the query and key vectors within each head—each token is represented by an 8-dimensional vector per head. When attention is computed, each head forms
a 5 x 5 attention matrix (since every token attends to all five tokens), and this happens independently for each of the four heads and both batches. As a result, the attention tensor has shape (2, 4, 5, 5), and the output tensor has shape (2, 4, 5, 8). In your actual assignment, these numbers will scale up—for example, with model dimension 256 and 8 heads, each head would use 
𝑑_k =32, and sequence lengths could be as large as 512.
"""

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=256, num_heads=8, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.fc_out = nn.Linear(d_model, d_model)
        self.attn = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)
        out, attn = self.attn(Q, K, V, mask)
        out = out.transpose(1,2).contiguous().view(batch_size, -1, self.num_heads*self.d_k)
        out = self.fc_out(out)
        out = self.dropout(out)
        return out

"""
x = torch.randn(2, 10, 256)
mha = MultiHeadAttention()
out, attn = mha(x, x, x)

print(out.shape)   # should be (2, 10, 256)

The MultiHeadAttention class implements the core mechanism of the Transformer architecture by allowing each token in a sequence to attend to every other token across multiple 
representation subspaces simultaneously. It first projects the input embeddings into learned query, key, and value vectors using linear layers, then splits these projections into 
multiple heads so that each head operates on a smaller-dimensional subspace. Each head independently computes scaled dot-product attention to capture different relational patterns
in the sequence, such as syntactic or long-range dependencies. The outputs from all heads are then concatenated and passed through a final linear projection to mix the information and 
restore the original model dimension. This design increases the model’s expressive power compared to single-head attention, enabling richer contextual representations while maintaining 
parallel computation efficiency
"""