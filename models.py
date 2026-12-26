import os
import math
import torch
from torch import nn
from torch.functional import F

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

config = {
    "n_emb": 2304,
    "n_ffn": 9216,
    "n_q_heads": 8,
    "n_k_v_heads": 4,
    "head_dim": 256,
    "n_query": 2048,
    "n_key_val": 2048,
    "vocab_size": 256000,
    "context_len": 8192,
    "sliding_window": 4096,
    "training": True,
}


class RotaryEmbedding(nn.Module):

    def __init__(self, dim, base):
        super().__init__()

        inv_freq = 1.0 / (
            base ** (
                torch.arange(0, dim, 2).float() / dim
            )
        )

        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x, positions):

        # x: [batch, heads, sequence, head_dim]
        # positions: [sequence]

        angles = torch.outer(
            positions.float(),
            self.inv_freq
        )

        cos = angles.cos()[None, None, :, :]
        sin = angles.sin()[None, None, :, :]

        # Split into corresponding dimension pairs
        x1, x2 = x.float().chunk(2, dim=-1)

        # Apply rotation matrix
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos

        return torch.cat([y1, y2], dim=-1).to(x.dtype)

class Gemma2Embedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config
        self.emb = nn.Embedding(config["vocab_size"], config["n_emb"])

    def forward(self, x):

        return self.emb(x)/self.config["n_emb"]

class Gemma2GQA(nn.Module):
    def __init__(self, config, layer_idx, allowed, positions):
        super().__init__()
        self.config = config
        self.rope_emb = RotaryEmbedding(config["head_dim"], 10000)
        self.q = nn.Linear(config["n_emb"], config["n_query"], bias=False)
        self.kv = nn.Linear(config["n_emb"], config["n_key_val"], bias=False)
        self.out = nn.Linear(config["n_query"], config["n_emb"], bias=False)
        self.positions = positions
        self.allowed = allowed

    def forward(self, x):
        B, T, _ = x.size()
        positions = self.positions[:T]
        query_proj = self.q(x)
        key_val_proj = self.kv(x)
        
        key_sub, val_sub = torch.chunk(key_val_proj, chunks=2, dim=-1)
        query = self.rope_emb(query_proj.view(B, T, 8, self.config["n_query"]//8).transpose(1, 2), positions)
        key = self.rope_emb(key_sub.view(B, T, 4, self.config["n_key_val"]//8).transpose(1, 2), positions)
        value = val_sub.view(B, T, 4, self.config["n_key_val"]//8).transpose(1, 2)
        key = key.repeat_interleave(2, dim=1)
        value = value.repeat_interleave(2, dim=1)
        attn = query @ key.transpose(-2, -1)
        attn = attn/math.sqrt(self.config["head_dim"])
        attn = 50*torch.tanh(attn/50)
        attn = attn.masked_fill(~self.allowed[:T, :T], float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        final_out = attn @ value
        final_out = final_out.transpose(1, 2).contiguous()
        final_out = final_out.view(B, T, -1)
        final = self.out(final_out)
        return final


class Gemma2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.gate_proj = nn.Linear(
            config["n_emb"], config["n_ffn"], bias=False
        )

        self.up_proj = nn.Linear(
            config["n_emb"], config["n_ffn"], bias=False
        )

        self.down_proj = nn.Linear(
            config["n_ffn"], config["n_emb"], bias=False
        )

    def forward(self, x):

        gate = F.gelu(
            self.gate_proj(x),
            approximate="tanh"
        )

        up = self.up_proj(x)

        return self.down_proj(gate * up)

class Gemma2RMSNorm(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.weight = nn.Parameter(
            torch.zeros(config["n_emb"])
        )

        self.eps = 1e-6

    def forward(self, x):

        original_dtype = x.dtype

        x = x.float()

        mean_square = x.pow(2).mean(
            dim=-1, keepdim=True
        )

        x = x * torch.rsqrt(mean_square + self.eps)

        x = x * (1 + self.weight.float())

        return x.to(original_dtype)

class Gemma2TransformerBlock(nn.Module):
    def __init__(self, config, layer_idx, allowed, positions):
        super().__init__()
        self.rms = Gemma2RMSNorm(config)
        self.attention = Gemma2GQA(config, layer_idx, allowed, positions)
        self.mlp = Gemma2MLP(config)
    def forward(self, x):
        res1 = x
        x1 = self.rms(x)
        x1 = self.attention(x)
        x2 = res + x1
        res2 = x2
        x3 = self.rms(x2)
        x3 = self.mlp(x3)
        return x3 + res2

class Gemma2(nn.Module):
    def __init__(self, config):
        self.emb = Gemma2Embedding(config)
        self.blocks = nn.ModuleList()
        self.rms = Gemma2RMSNorm(config)
        self.head = nn.Linear(config["n_query"], config["vocab_size"])

        positions = torch.arange(config["context_len"])
        j = positions[None, :]
        i = positions[:, None]
        allowed = j <= i
        allowed_odd = allowed.clone() & (i - j) < config["sliding_window"]
        torch.register_buffer("allowed_even", allowed)
        torch.register_buffer("allowed_odd", allowed_odd)
        torch.register_buffer("positions", positions)
        for layer_idx in range(18):
            if config["sliding_window"] is not None and layer_idx % 2 == 0:
                self.blocks.append(Gemma2TransformerBlock(
                    config, layer_idx, self.allowed, self.positions
                ))
            else:
                self.blocks.append(Gemma2TransformerBlock(
                    config, layer_idx, self.allowed_odd, self.positions
                ))
    def forward(self, x):
        x = self.emb(x)
        x = self.blocks(x)
        x = self.rms(x)
        x = self.head(x)
        return x
            
        


if __name__ == "__main__":
    n = torch.arange(config["context_len"])
    j = n[None, :]
    i = n[:, None]
    allowed = j <= i
    layer_idx = 0
    if config["sliding_window"] is not None and layer_idx % 2 == 0:
        allowed &= (i - j) < config["sliding_window"]

    positions = torch.arange(config["context_len"])
    model = Gemma2GQA(config, 0, allowed, positions)
    x = torch.rand(1, 10, 2304)
    y1 = model(x)
    print(y1.shape)