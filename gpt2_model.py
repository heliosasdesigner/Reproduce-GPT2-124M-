# GPT-2 (124M) as built in Section 1 of Karpathy's "Let's reproduce GPT-2 (124M)", written from build-nanogpt
# commit 9ac321e (https://github.com/karpathy/build-nanogpt), plus generate_topk for sampling.
import math
import threading
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    block_size: int = 1024   # max sequence length
    vocab_size: int = 50257  # 50,000 BPE merges + 256 byte tokens + 1 <|endoftext|>
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    tie: bool = True         # share wte and lm_head (the 1:06:14 change); False = before it
    flash: bool = False      # Section 2's fused attention kernel (F.scaled_dot_product_attention); train_gpt2.py turns it on


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)  # q, k, v for all heads in one matmul
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self.n_head, self.n_embd, self.flash = config.n_head, config.n_embd, config.flash
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size))

    def forward(self, x, shapes=None):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if self.flash and shapes is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # same result, never stores the T x T matrix
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            y = att @ v                                                  # (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                 # heads side by side again
        if shapes is not None:
            shapes += [("x", x.shape), ("qkv", qkv.shape), ("q", q.shape), ("att", att.shape), ("y heads", (B, self.n_head, T, C // self.n_head)), ("y", y.shape)]
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))  # pre-norm: the residual stream itself is never normalised
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie:
            self.transformer.wte.weight = self.lm_head.weight  # weight sharing scheme
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.config.block_size, f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


SIZES = {  # from_pretrained's table (0:28:08)
    "gpt2": dict(n_layer=12, n_head=12, n_embd=768),
    "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),
    "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),
    "gpt2-xl": dict(n_layer=48, n_head=25, n_embd=1600),
}
TRANSPOSED = ["attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"]  # OpenAI's Conv1D


# ---- For comparison only: Build GPT's attention ("Let's build GPT"), one module per head, then concatenate. Given GPT-2's
# biases and no dropout, so that copy_heads() can load a CausalSelfAttention's weights into it and both compute the same thing.
class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key, self.query, self.value = (nn.Linear(n_embd, head_size) for _ in range(3))
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))  # one mask per head

    def forward(self, x):
        B, T, C = x.shape
        k, q = self.key(x), self.query(x)                                  # (B, T, hs)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5                 # (B, T, T)
        wei = F.softmax(wei.masked_fill(self.tril[:T, :T] == 0, float("-inf")), dim=-1)
        return wei @ self.value(x)                                          # (B, T, hs)


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        hs = config.n_embd // config.n_head
        self.heads = nn.ModuleList([Head(config.n_embd, hs, config.block_size) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.n_embd, config.n_embd)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))    # the concatenation, done explicitly


def copy_heads(attn, mha):
    """Load a CausalSelfAttention's weights into a MultiHeadAttention: c_attn's rows are q, then k, then v, head after head."""
    C, nh = attn.n_embd, attn.n_head
    hs, W, b = C // nh, attn.c_attn.weight.data, attn.c_attn.bias.data
    for h, head in enumerate(mha.heads):
        for part, lin in enumerate((head.query, head.key, head.value)):
            rows = slice(part * C + h * hs, part * C + (h + 1) * hs)
            lin.weight.data.copy_(W[rows]); lin.bias.data.copy_(b[rows])
    mha.proj.load_state_dict(attn.c_proj.state_dict())
    return mha


def from_pretrained(sd_hf, name="gpt2"):
    """GPT.from_pretrained at 9ac321e, given Hugging Face's state_dict: copy by name, transpose OpenAI's Conv1D weights."""
    model = GPT(GPTConfig(**SIZES[name]))
    sd = model.state_dict()
    keys = [k for k in sd if not k.endswith(".attn.bias")]                     # our mask buffers
    keys_hf = [k for k in sd_hf if not k.endswith(".attn.masked_bias") and not k.endswith(".attn.bias")]
    assert len(keys_hf) == len(keys), f"mismatched keys: {len(keys_hf)} != {len(keys)}"
    for k in keys_hf:
        with torch.no_grad():
            if any(k.endswith(w) for w in TRANSPOSED):
                assert sd_hf[k].shape[::-1] == sd[k].shape
                sd[k].copy_(sd_hf[k].t())
            else:
                assert sd_hf[k].shape == sd[k].shape
                sd[k].copy_(sd_hf[k])
    return model


_HF_IMPORT_LOCK = threading.Lock()


def hf_gpt2():
    """Hugging Face's GPT2Config and GPT2LMHeadModel, imported under one process-wide lock.
    transformers' lazy importer is not thread-safe on its first import: Streamlit runs each browser session in its own
    thread, and a second session that starts the import while the first is still inside it gets
    "ImportError: cannot import name 'GPT2Config' from 'transformers'". Every transformers import goes through here."""
    with _HF_IMPORT_LOCK:
        from transformers import GPT2Config, GPT2LMHeadModel
    return GPT2Config, GPT2LMHeadModel


def n_params(model):
    return sum(p.numel() for p in model.parameters())  # parameters() yields a shared tensor once


class DataLoaderLite:
    # Section 3 (2:57:32) adds process_rank and num_processes; the defaults give Section 1's loader.
    def __init__(self, tokens, B, T, process_rank=0, num_processes=1):
        self.tokens, self.B, self.T = tokens, B, T
        self.process_rank, self.num_processes = process_rank, num_processes
        self.current_position = B * T * process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position: self.current_position + B * T + 1]
        x, y = buf[:-1].view(B, T), buf[1:].view(B, T)
        self.current_position += B * T * self.num_processes
        # Each rank checks its own position, so ranks can reset at different steps.
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_position = B * T * self.process_rank
        return x, y


@torch.no_grad()
def generate_topk(model, idx, max_length=30, top_k=50, seed=42):
    """Sample until each row is max_length tokens long: softmax over the last position, keep the top k
    probabilities, renormalise, draw one (as in the lecture's sampling loop)."""
    g = torch.Generator(device=idx.device).manual_seed(seed)
    while idx.size(1) < max_length:
        logits, _ = model(idx[:, -model.config.block_size:])
        probs = F.softmax(logits[:, -1, :], dim=-1)
        topk_probs, topk_idx = torch.topk(probs, top_k, dim=-1)
        ix = torch.multinomial(topk_probs, 1, generator=g)
        idx = torch.cat((idx, torch.gather(topk_idx, -1, ix)), dim=1)
    return idx
