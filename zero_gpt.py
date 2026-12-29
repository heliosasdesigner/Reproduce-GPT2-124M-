# zero_gpt.py: the recipe's first part, "From zero to a GPT", as one file that grows a block at a time.
# Each "# step:" block is one recipe step: build_recipe.py shows each block on its own step, so the page and this file never differ.
# Run: python zero_gpt.py   (the CPU is enough, a few minutes; ZERO_STEPS=50 makes every training run short)
# Based on Andrej Karpathy's lecture "Let's build GPT: from scratch, in code, spelled out" (github.com/karpathy/ng-video-lecture, MIT licence).

# step: recipe-zero-text
import os, urllib.request
import torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(1337)
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
if not os.path.exists("input.txt"):
    urllib.request.urlretrieve(URL, "input.txt")
text = open("input.txt", encoding="utf-8").read()
chars = sorted(set(text))                    # every distinct character is one token
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(chars[i] for i in ids)
data = torch.tensor(encode(text))
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]    # the model never trains on the last 10%
B, T = 32, 8                                 # 32 rows per batch, 8 characters of context

def get_batch(split):
    d = train_data if split == "train" else val_data
    i = torch.randint(len(d) - T, (B,))
    x = torch.stack([d[j:j + T] for j in i])
    y = torch.stack([d[j + 1:j + T + 1] for j in i])   # each answer is the character after its input
    return x, y

print(f"{len(text)} characters, {V} distinct; round trip: {decode(encode('hello'))}")

# step: recipe-zero-bigram
class Bigram(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(V, V)      # row c: a score for every character that could follow c

    def forward(self, idx, targets=None):
        logits = self.table(idx)             # (B, T, V): scores for the next character at every position
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(-1, V), targets.view(-1))

x, y = get_batch("train")
print(f"loss before training {Bigram()(x, y)[1].item():.2f}; a uniform guess gives ln {V} = {torch.log(torch.tensor(V)).item():.2f}")

# step: recipe-zero-train
@torch.no_grad()
def estimate(model, n=200):
    model.eval()
    out = {s: round(torch.stack([model(*get_batch(s))[1] for _ in range(n)]).mean().item(), 4) for s in ("train", "val")}
    model.train()
    return out

@torch.no_grad()
def generate(model, n=200):
    idx = torch.zeros((1, 1), dtype=torch.long)          # start from character 0, the newline
    for _ in range(n):
        logits, _ = model(idx[:, -T:])                   # never more than T characters of context
        p = F.softmax(logits[:, -1], dim=-1)             # only the last position predicts the next character
        idx = torch.cat([idx, torch.multinomial(p, 1)], dim=1)
    return decode(idx[0].tolist())

STEPS = int(os.environ.get("ZERO_STEPS", 5000))

def train(model, lr):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(STEPS):
        if step % 1000 == 0:
            print(step, estimate(model))
        _, loss = model(*get_batch("train"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    print(STEPS, estimate(model), f"{sum(p.numel() for p in model.parameters()):,} parameters")
    print(generate(model))

train(Bigram(), lr=1e-2)

# step: recipe-zero-attention
C = 32                                       # numbers that describe each token

class Head(nn.Module):
    def __init__(self, hs):
        super().__init__()
        self.key, self.query, self.value = (nn.Linear(C, hs, bias=False) for _ in range(3))
        self.register_buffer("mask", torch.tril(torch.ones(T, T)))

    def forward(self, x):                    # x: (B, t, C), t <= T
        t = x.shape[1]
        k, q, v = self.key(x), self.query(x), self.value(x)            # (B, t, hs) each
        w = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5             # (B, t, t): how much each position wants each other one
        w = w.masked_fill(self.mask[:t, :t] == 0, float("-inf"))      # a position sees only itself and the past
        return F.softmax(w, dim=-1) @ v                                # (B, t, hs): a weighted mix of the past

class TinyGPT(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.tok = nn.Embedding(V, C)        # what each character is
        self.pos = nn.Embedding(T, C)        # where it stands in the window
        self.body = body                     # this step: one head; the next steps put more here
        self.lm_head = nn.Linear(C, V)

    def forward(self, idx, targets=None):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        logits = self.lm_head(self.body(x))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(-1, V), targets.view(-1))

train(TinyGPT(Head(C)), lr=1e-3)

# step: recipe-zero-heads
class MultiHead(nn.Module):
    def __init__(self, n_head):
        super().__init__()
        self.heads = nn.ModuleList(Head(C // n_head) for _ in range(n_head))   # each head can look for something else
        self.proj = nn.Linear(C, C)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))       # side by side, back to (B, t, C)

def FeedForward():                           # each token on its own: work on what attention gathered
    return nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C))

train(TinyGPT(nn.Sequential(MultiHead(4), FeedForward())), lr=1e-3)

# step: recipe-zero-blocks
class Block(nn.Module):
    def __init__(self, n_head):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(C), MultiHead(n_head)
        self.ln2, self.mlp = nn.LayerNorm(C), FeedForward()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))       # add, do not replace: the input still flows straight through
        return x + self.mlp(self.ln2(x))

train(TinyGPT(nn.Sequential(Block(4), Block(4), Block(4), nn.LayerNorm(C))), lr=1e-3)

# step: recipe-zero-names
# Nothing new to run: this is a GPT. GPT-2 is the same design, bigger, with OpenAI's names, so its weights load by name (Section 1).
#   this file            GPT-2 124M
#   tok, pos             transformer.wte, transformer.wpe (wte also serves as lm_head: one shared table)
#   Block x 3            transformer.h x 12: ln_1, attn, ln_2, mlp
#   Head's key, query,   attn.c_attn, one Linear for all heads' q, k, v, then attn.c_proj
#     value, and proj
#   FeedForward          mlp.c_fc, GELU (tanh form), mlp.c_proj
#   final LayerNorm      transformer.ln_f
#   V = 65 characters    vocab_size 50,257 GPT-2 tokens (tiktoken)
#   T = 8, C = 32        block_size 1,024, n_embd 768, n_head 12
