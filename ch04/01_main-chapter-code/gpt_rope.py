# RoPE 版本的 GPT 示例（基于你给出的脚本改造）
# 主要变更：用 Rotary Positional Embeddings（RoPE）替代可学习位置嵌入

import tiktoken
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import math

#####################################
# Chapter 2（不变）
#####################################
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True, num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)
    return dataloader


#####################################
# Rotary helper
#####################################
def rotate_every_two(x):
    # x: (..., dim)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    # (x1, x2) -> (-x2, x1) rotated by 90 degrees in each pair
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_pos_emb(x, cos, sin):
    # x: (..., seq_len, dim)
    # cos/sin: (seq_len, dim) or (1, seq_len, dim)
    # apply rotation to each pair
    # Implementation works if last dim is even
    return (x * cos) + (rotate_every_two(x) * sin)


class RotaryEmbedding(nn.Module):
    """
    Precomputes cos & sin for rotary embeddings up to max_seq_len for given head_dim.
    Implementation uses frequencies as in GPT-NeoX / GPT-J style:
      freq = 1.0 / (base ** (2i / head_dim))
    """
    def __init__(self, head_dim, max_seq_len=2048, base=10000):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base

        # create inverse frequencies (head_dim/2 values)
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        # positions
        t = torch.arange(max_seq_len).float()
        # outer product -> (max_seq_len, head_dim/2)
        freqs = torch.outer(t, inv_freq)  # (seq, head_dim/2)

        # build cos/sin caches interleaved to full head_dim:
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq, head_dim)
        # compute cos and sin
        cos_cached = torch.cos(emb)
        sin_cached = torch.sin(emb)

        # register as buffers so they move with to(device) and saved in state_dict
        # shape: (max_seq_len, head_dim)
        self.register_buffer("cos_cached", cos_cached, persistent=False)
        self.register_buffer("sin_cached", sin_cached, persistent=False)

    def get_cos_sin(self, seq_len, device=None, dtype=None):
        # Return shaped (1, seq_len, head_dim) for broadcasting with (batch, heads, seq_len, head_dim)
        cos = self.cos_cached[:seq_len, :].to(device=device, dtype=dtype).unsqueeze(0)
        sin = self.sin_cached[:seq_len, :].to(device=device, dtype=dtype).unsqueeze(0)
        return cos, sin


#####################################
# Chapter 3（改造：MultiHeadAttention + RoPE）
#####################################
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False, use_rope=True):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        # causal mask buffer
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

        # RoPE support: precompute cos/sin for rotary
        self.use_rope = use_rope
        if self.use_rope:
            # head_dim must be even for RoPE
            assert self.head_dim % 2 == 0, "head_dim must be even for RoPE"
            self.rotary = RotaryEmbedding(self.head_dim, max_seq_len=context_length)

    def forward(self, x):
        # x: (batch, seq_len, d_in)
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)    # (b, seq_len, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # reshape -> (b, num_heads, seq_len, head_dim)
        def reshape_to_heads(tensor):
            t = tensor.view(b, num_tokens, self.num_heads, self.head_dim)
            return t.permute(0, 2, 1, 3)  # (b, heads, seq, head_dim)

        keys = reshape_to_heads(keys)
        queries = reshape_to_heads(queries)
        values = reshape_to_heads(values)

        # Apply RoPE to queries and keys (if enabled)
        if self.use_rope:
            # cos/sin shape: (1, seq_len, head_dim)
            cos, sin = self.rotary.get_cos_sin(num_tokens, device=queries.device, dtype=queries.dtype)
            # expand to (1, 1, seq_len, head_dim) to broadcast over batch & heads
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            # queries/keys shape: (b, heads, seq, head_dim)
            queries = apply_rotary_pos_emb(queries, cos, sin)
            keys = apply_rotary_pos_emb(keys, cos, sin)

        # compute attention scores: (b, heads, seq, seq)
        attn_scores = torch.matmul(queries, keys.transpose(-2, -1))  # dot product per head
        # scale
        attn_scores = attn_scores / math.sqrt(self.head_dim)

        # causal mask
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens].to(device=x.device)
        attn_scores = attn_scores.masked_fill(mask_bool.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # context: (b, heads, seq, head_dim)
        context = torch.matmul(attn_weights, values)

        # combine heads: (b, seq, d_out)
        context = context.permute(0, 2, 1, 3).contiguous().view(b, num_tokens, self.d_out)
        context = self.out_proj(context)

        return context


#####################################
# Chapter 4（其余组件不变）
#####################################
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
    def forward(self, x):
        means = x.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(means + self.eps)
        return (x_normed * self.scale).to(dtype=x.dtype)


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))
        ))


class SwiGLU(nn.Module):
    def __init__(self, embed_dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or 2 * embed_dim
        self.w1 = nn.Linear(embed_dim, hidden_dim)
        self.w2 = nn.Linear(embed_dim, hidden_dim)
        self.w3 = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x):
        return self.w3(self.w1(x) * F.silu(self.w2(x)))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
            use_rope=cfg.get("use_rope", True)
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        # note: we intentionally remove learnable positional embedding when using RoPE
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        x = tok_embeds  # no pos_emb added: RoPE is applied inside attention
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


def generate_text_simple(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def main():
    GPT_CONFIG_124M = {
        "vocab_size": 50257,
        "context_length": 1024,
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 12,
        "drop_rate": 0.1,
        "qkv_bias": False,
        "use_rope": True
    }

    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.eval()

    start_context = "Hello, I am"
    tokenizer = tiktoken.get_encoding("gpt2")
    encoded = tokenizer.encode(start_context)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)

    print(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
    print("\nInput text:", start_context)
    print("Encoded input text:", encoded)
    print("encoded_tensor.shape:", encoded_tensor.shape)

    out = generate_text_simple(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=10,
        context_size=GPT_CONFIG_124M["context_length"]
    )
    decoded_text = tokenizer.decode(out.squeeze(0).tolist())

    print(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
    print("\nOutput:", out)
    print("Output length:", len(out[0]))
    print("Output text:", decoded_text)


if __name__ == "__main__":
    main()
