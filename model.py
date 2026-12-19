import torch, torch.nn as nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(s, n_embd, n_head, dropout):
        super().__init__()
        s.n_head = n_head
        s.ln1 = nn.LayerNorm(n_embd); s.ln2 = nn.LayerNorm(n_embd)
        s.qkv = nn.Linear(n_embd, 3*n_embd); s.proj = nn.Linear(n_embd, n_embd)
        s.mlp = nn.Sequential(nn.Linear(n_embd, 4*n_embd), nn.GELU(),
                              nn.Linear(4*n_embd, n_embd), nn.Dropout(dropout))
        s.drop = nn.Dropout(dropout)
    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(C, dim=2)
        q, k, v = [t.view(B, T, s.n_head, C//s.n_head).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + s.drop(s.proj(y))
        return x + s.mlp(s.ln2(x))

class TinyGPT(nn.Module):
    def __init__(s, vocab_size, block_size, n_layer, n_head, n_embd, dropout=0.1):
        super().__init__()
        s.block_size = block_size
        s.tok = nn.Embedding(vocab_size, n_embd)
        s.pos = nn.Embedding(block_size, n_embd)
        s.blocks = nn.ModuleList([Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        s.ln = nn.LayerNorm(n_embd)
        s.head = nn.Linear(n_embd, vocab_size, bias=False)
    def forward(s, idx, targets=None):
        B, T = idx.shape
        x = s.tok(idx) + s.pos(torch.arange(T, device=idx.device))
        for b in s.blocks: x = b(x)
        logits = s.head(s.ln(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
