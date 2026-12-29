# From zero to GPT-2 (124M), step by step · 從零到 GPT-2，一步一步

First a small GPT built a block at a time on a laptop (zero_gpt.py, code that runs), then the video's steps, then the run on rented GPUs (Vast.ai). 先在筆電上一塊一塊建一個小 GPT（zero_gpt.py，程式碼都能跑），再照影片的步驟，最後在租來的 GPU（Vast.ai）上正式訓練。

Following Karpathy's [“Let's reproduce GPT-2 (124M)”](https://www.youtube.com/watch?v=l8pRSuU81PU), all four sections, and [build-nanogpt](https://github.com/karpathy/build-nanogpt). Each step: what to do, how to check it, what usually goes wrong. Numbers for this model were measured for these notes; the others are from the video, its chapter titles, build-nanogpt's code or the GPT-2 and GPT-3 papers, and the T4 note is from our own Colab test. Prove the model right on the reference weights before training it, prove the loop right on one batch before real data, and keep the loss unchanged while making it fast.

每一步：做甚麼、怎樣檢查、通常哪裡出錯。先用參考權重證明模型正確再訓練；先用一個批次證明迴圈正確再用真實資料；加速時保持損失不變。

## From zero: a GPT on your laptop, one block at a time · 從零開始：在筆電上一塊一塊拼出 GPT

### 1. Text in, numbers out: every character becomes a token · 文字進，數字出：每個字元變成一個 token

Before the video: Karpathy's “Let's build GPT” lecture, as one file that grows (zero_gpt.py) · 影片之前：Karpathy 的「Let's build GPT」課，寫成一個逐步長大的檔案（zero_gpt.py） · first taught in Build GPT · Full GPT, step 4 (read the text, characters to integers, split) · first taught in Build GPT · Full GPT, step 5 (cut random batches of chunks)

**Do · 做**: A language model reads numbers, not letters. Download Tiny Shakespeare (1,115,394 characters), give each of its 65 distinct characters an integer (that integer is a token), and keep the last 10% aside for validation. A batch is B = 32 random windows of T = 8 tokens; the target `y` is the same window moved on by one character, so every position asks its own question: what comes next?\
語言模型讀的是數字，不是字母。下載 Tiny Shakespeare（1,115,394 個字元），替其中 65 個不同的字元各配一個整數（這個整數就是 token），最後 10% 留作驗證。一個批次是 B = 32 個隨機視窗，每個 T = 8 個 token；目標 `y` 是同一個視窗往後移一個字元，所以每個位置都有自己的題目：下一個字是甚麼？

**Check · 檢查**: It prints `1115394 characters, 65 distinct; round trip: hello`, and `y[0, :-1]` equals `x[0, 1:]`.\
它印出 `1115394 characters, 65 distinct; round trip: hello`，而且 `y[0, :-1]` 等於 `x[0, 1:]`。

**Watch out · 小心**: Never train on the validation 10%: its loss is the only honest measure of how the model does on text it has not seen.\
不要用那 10% 驗證資料訓練：只有它的損失能誠實量出模型面對沒見過的文字時表現如何。

```python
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
```

### 2. The smallest model: a lookup table · 最小的模型：一張查找表

Before the video: Karpathy's “Let's build GPT” lecture, as one file that grows (zero_gpt.py) · 影片之前：Karpathy 的「Let's build GPT」課，寫成一個逐步長大的檔案（zero_gpt.py） · first taught in Build GPT · GPT, step 3 (bigram baseline: loss, generation, a training script) · first taught in Build GPT · BatchNorm, step 1 (makemore Part 3: fix the initial loss)

**Do · 做**: A table with one row per character: row c holds a score for every character that might follow c. The scores are called logits. `F.cross_entropy` turns them into probabilities and gives the loss: minus the log of the probability the model gave the right next character, averaged over every position.\
一張表，每個字元一行：第 c 行裡，是每個可能跟在 c 後面的字元各一個分數。這些分數叫 logits。`F.cross_entropy` 把它們變成機率並算出損失：模型給正確下一個字元的機率取 log 再加負號，對所有位置取平均。

**Check · 檢查**: Before any training the loss is 4.69, a little above ln 65 = 4.17, the loss of an even guess over 65 characters: the random table is not flat. Far above it would mean over-confident starting scores (Build GPT, BatchNorm step 1).\
還沒訓練時損失是 4.69，略高於 ln 65 = 4.17，也就是在 65 個字元中平均亂猜的損失：隨機的表並不平。遠高於它，表示起始分數過度自信（Build GPT，BatchNorm 第 1 步）。

**Watch out · 小心**: `logits.view(-1, V)` and `targets.view(-1)` must line up row for row: B·T = 256 rows, each with its own answer.\
`logits.view(-1, V)` 和 `targets.view(-1)` 必須一行對一行：B·T = 256 行，每行有自己的答案。

```python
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
```

### 3. Train it, then let it write · 訓練它，再讓它寫

Before the video: Karpathy's “Let's build GPT” lecture, as one file that grows (zero_gpt.py) · 影片之前：Karpathy 的「Let's build GPT」課，寫成一個逐步長大的檔案（zero_gpt.py） · first taught in Build GPT · Full GPT, step 12 (train it, then let it write)

**Do · 做**: This loop trains every model from here to GPT-2: take a batch, compute the loss, `zero_grad`, `backward()` (the gradients: which way each number in the model should move to lower the loss), `opt.step()` (AdamW moves them). `estimate` averages the loss over 200 batches of each split; `generate` starts from a newline and keeps drawing the next character from the probabilities.\
從這裡到 GPT-2，每個模型都用這個迴圈訓練：取一批、算損失、`zero_grad`、`backward()`（梯度：模型裡每個數字該往哪邊動，損失才會下降）、`opt.step()`（AdamW 移動它們）。`estimate` 在每個分割上各取 200 批平均損失；`generate` 從換行符開始，按機率一個一個抽下一個字元。

**Check · 檢查**: After 5,000 steps the validation loss is 2.4848 (4,225 parameters). The text has word-sized pieces and line breaks but no sense: a table that sees one character cannot do better.\
5,000 步之後驗證損失是 2.4848（4,225 個參數）。文字有像字詞的片段和換行，但沒有意思：只看一個字元的表做不到更好。

**Watch out · 小心**: `zero_grad` on every step: PyTorch adds new gradients onto the old ones until you clear them.\
每一步都要 `zero_grad`：PyTorch 會把新梯度加在舊梯度上，直到你清掉為止。

```python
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
```

### 4. Let earlier characters speak: one attention head · 讓前面的字元說話：一個注意力頭

Before the video: Karpathy's “Let's build GPT” lecture, as one file that grows (zero_gpt.py) · 影片之前：Karpathy 的「Let's build GPT」課，寫成一個逐步長大的檔案（zero_gpt.py） · first taught in Build GPT · GPT, step 9 (version 4: self-attention) · first taught in Build GPT · Full GPT, step 6 (one attention head)

**Do · 做**: Each character now becomes C = 32 numbers: what it is (`tok`) plus where it stands (`pos`). One attention head lets each position gather from the positions before it. Every position makes a query (what it looks for), a key (what it holds) and a value (what it passes on); query · key scores decide how much of each value to take. The mask hides the future, so no position can read the character it must predict.\
每個字元現在變成 C = 32 個數：它是甚麼（`tok`）加上它在哪裡（`pos`）。一個注意力頭讓每個位置從它之前的位置收集資訊。每個位置產生一個 query（它在找甚麼）、一個 key（它有甚麼）和一個 value（它要傳出去的）；query · key 的分數決定每個 value 取多少。遮罩把未來遮住，所以沒有位置能讀到它要預測的字元。

**Check · 檢查**: Validation loss 2.4051, below the table's 2.4848 (7,553 parameters).\
驗證損失 2.4051，低於查找表的 2.4848（7,553 個參數）。

**Watch out · 小心**: Without the mask the loss dives towards 0 and the model is useless: it is reading the answer. check_zero.py removes the mask on purpose and must catch it.\
沒有遮罩，損失會跌向 0，模型卻沒用：它在偷看答案。check_zero.py 刻意拿掉遮罩，必須抓得到。

```python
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
```

### 5. Several heads, then a feed-forward layer · 多個頭，再加一層前饋網絡

Before the video: Karpathy's “Let's build GPT” lecture, as one file that grows (zero_gpt.py) · 影片之前：Karpathy 的「Let's build GPT」課，寫成一個逐步長大的檔案（zero_gpt.py） · first taught in Build GPT · Full GPT, step 7 (several heads, then a projection) · first taught in Build GPT · Full GPT, step 8 (feed-forward)

**Do · 做**: Four heads of 8 numbers each look for different things side by side; their outputs are joined back to C = 32 and mixed by `proj`. Then a small two-layer network (`FeedForward`: 4 × wider inside, GELU) works on each token on its own. Attention gathers; the feed-forward works on what was gathered.\
四個頭、每個 8 個數，並排各找不同的東西；輸出接回 C = 32，再由 `proj` 混合。接着一個兩層的小網絡（`FeedForward`：中間寬 4 倍，GELU）逐個 token 處理。注意力負責收集；前饋網絡處理收集到的東西。

**Check · 檢查**: Validation loss 2.1901 (16,961 parameters).\
驗證損失 2.1901（16,961 個參數）。

```python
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
```

### 6. Stack blocks: residual connections and LayerNorm · 疊起區塊：殘差連接與 LayerNorm

Before the video: Karpathy's “Let's build GPT” lecture, as one file that grows (zero_gpt.py) · 影片之前：Karpathy 的「Let's build GPT」課，寫成一個逐步長大的檔案（zero_gpt.py） · first taught in Build GPT · Full GPT, step 9 (the block: add, do not replace) · first taught in Build GPT · GPT, step 28 (the block: heads, feed-forward, residuals, LayerNorm)

**Do · 做**: A block is attention, then feed-forward. Each adds its result to its input (`x = x + ...`) and reads a LayerNorm-ed copy (mean 0, spread 1 for every token). The additions keep a straight path from the loss back to the first block, so a deep stack still trains. Stack three blocks and a final LayerNorm.\
一個區塊是注意力，然後前饋網絡。兩者都把結果加回輸入（`x = x + ...`），讀的是經過 LayerNorm 的副本（每個 token 平均 0、寬度 1）。這些加法讓損失有一條直路回到第一個區塊，所以疊得很深也訓練得動。疊三個區塊，最後再一個 LayerNorm。

**Check · 檢查**: Validation loss 2.0699 (42,369 parameters), the lowest of the four, and the sample looks more like lines of a play. All four models trained 5,000 steps on a CPU; check_zero.py reruns them and refuses the numbers if any step fails to improve.\
驗證損失 2.0699（42,369 個參數），四個之中最低，樣本也更像劇本的台詞。四個模型都在 CPU 上訓練 5,000 步；check_zero.py 會重跑，任何一步沒有進步就不接受這些數字。

**Watch out · 小心**: LayerNorm goes before attention and the MLP (pre-norm, as in GPT-2), not after them as in the 2017 Transformer paper.\
LayerNorm 放在注意力和 MLP 之前（pre-norm，GPT-2 的做法），不是 2017 年 Transformer 論文那樣放在之後。

```python
class Block(nn.Module):
    def __init__(self, n_head):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(C), MultiHead(n_head)
        self.ln2, self.mlp = nn.LayerNorm(C), FeedForward()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))       # add, do not replace: the input still flows straight through
        return x + self.mlp(self.ln2(x))

train(TinyGPT(nn.Sequential(Block(4), Block(4), Block(4), nn.LayerNorm(C))), lr=1e-3)
```

### 7. This is a GPT: map it to GPT-2's names · 這就是一個 GPT：對上 GPT-2 的名稱

Before the video: Karpathy's “Let's build GPT” lecture, as one file that grows (zero_gpt.py) · 影片之前：Karpathy 的「Let's build GPT」課，寫成一個逐步長大的檔案（zero_gpt.py） · first taught in Build GPT · GPT, step 29 (scale up, and decoder-only)

**Do · 做**: GPT-2 124M is the same design, larger: 12 blocks, 12 heads, 768 numbers per token, 1,024 tokens of context, 50,257 tokens from a byte-pair tokenizer instead of 65 characters, one Linear for all heads' q, k and v, and the input table shared with the output layer. The next steps load OpenAI's real weights, so Section 1 writes the model again with OpenAI's names.\
GPT-2 124M 是同一個設計，只是更大：12 個區塊、12 個頭、每個 token 768 個數、1,024 個 token 的上下文、用位元組對（byte-pair）分詞器的 50,257 個 token 取代 65 個字元、所有頭的 q、k、v 用同一個 Linear，以及輸入表與輸出層共用。接下來要載入 OpenAI 真正的權重，所以第 1 部分用 OpenAI 的名稱重寫一次模型。

**Check · 檢查**: You can say which line of this file each GPT-2 name replaces.\
你說得出 GPT-2 的每個名稱取代這個檔案的哪一行。

**Watch out · 小心**: Do not run the full training on a laptop: Section 1 checks the model against OpenAI's weights and on one small batch; the full run needs a GPU (Section 2 on).\
不要在筆電上跑完整的訓練：第 1 部分用 OpenAI 的權重和一小批資料檢查模型；完整的訓練要用 GPU（第 2 部分起）。

```python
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
```

## Before any code: the target · 動手之前：目標

### 8. Pick the reference and write down its numbers · 選定參考模型，記下它的數字

▶ [0:00:00](https://www.youtube.com/watch?v=l8pRSuU81PU&t=0s) intro: Let’s reproduce GPT-2 (124M) · ▶ [0:03:39](https://www.youtube.com/watch?v=l8pRSuU81PU&t=219s) exploring the GPT-2 (124M) OpenAI checkpoint

**Do · 做**: Load the reference checkpoint with Hugging Face (`GPT2LMHeadModel.from_pretrained("gpt2")`). Print every `state_dict` key with its shape, count the parameters, sample a few completions with a fixed seed, and note its loss on one fixed batch. These are the numbers your own code must hit.\
用 Hugging Face 載入參考 checkpoint（`GPT2LMHeadModel.from_pretrained("gpt2")`）。列出每個 `state_dict` 鍵和形狀、數參數、用固定種子取樣幾段文字，並記下它在一個固定批次上的損失。這些就是你自己的程式要對上的數字。

**Check · 檢查**: You have the list of names and shapes, the count (124,439,808 for GPT-2 small) and reference outputs to compare against later.\
手上有名稱與形狀的清單、參數總數（GPT-2 small 是 124,439,808），以及之後用來比對的參考輸出。

**Watch out · 小心**: Trust the count, not the paper: GPT-2's paper printed 117M for this model.\
相信數出來的數字，不要信論文：GPT-2 論文把這個模型印成 117M。

## Section 1: build the model, prove it right · 第 1 部分：建模型，證明它正確

### 9. Write the module with the reference's names and shapes · 用參考模型的名稱和形狀寫模組

▶ [0:13:47](https://www.youtube.com/watch?v=l8pRSuU81PU&t=827s) SECTION 1: implementing the GPT-2 nn.Module

**Do · 做**: `GPTConfig` (block_size 1,024, vocab_size 50,257, n_layer 12, n_head 12, n_embd 768); `GPT` with `transformer = ModuleDict(wte, wpe, h, ln_f)` and `lm_head` without a bias; each `Block` is `x = x + attn(ln_1(x))` then `x = x + mlp(ln_2(x))`; the MLP is `c_fc` → GELU (tanh) → `c_proj`; attention is `c_attn` (3C) → heads → `c_proj`. Use the same attribute names so the weights load by name.\
`GPTConfig`（block_size 1,024、vocab_size 50,257、n_layer 12、n_head 12、n_embd 768）；`GPT` 內有 `transformer = ModuleDict(wte, wpe, h, ln_f)` 和不帶 bias 的 `lm_head`；每個 `Block` 是 `x = x + attn(ln_1(x))` 再 `x = x + mlp(ln_2(x))`；MLP 是 `c_fc` → GELU（tanh）→ `c_proj`；注意力是 `c_attn`（3C）→ 分頭 → `c_proj`。屬性名稱要一樣，權重才能按名字載入。

**Check · 檢查**: Your parameter count equals the reference's, and key by key every name and shape matches: 149 tensors, of which 48 are stored transposed by the reference, and 12 mask buffers that are not parameters. Every reshape matches the Shape boxes.\
參數總數等於參考模型的；逐個鍵比對，名稱和形狀都對上：共 149 個張量，其中 48 個在參考模型裡是轉置存放的，另有 12 個遮罩緩衝區不算參數。每一次改形狀都與形狀框一致。

**Watch out · 小心**: A wrong `.view` or a missing transpose often runs without any error; only a numeric comparison catches it.\
錯的 `.view` 或漏了轉置，往往照樣能跑、不報錯；只有數值比對才抓得到。

### 10. Load the reference weights and compare logits · 載入參考權重，比對 logits

▶ [0:28:08](https://www.youtube.com/watch?v=l8pRSuU81PU&t=1688s) loading the huggingface/GPT-2 parameters

**Do · 做**: `from_pretrained`: build your model, read the reference `state_dict`, skip the attention mask buffers, copy every tensor by name, and transpose the four Conv1D kinds (`c_attn`, `attn.c_proj`, `c_fc`, `mlp.c_proj`).\
`from_pretrained`：建立你的模型，讀入參考的 `state_dict`，跳過注意力遮罩緩衝區，按名字複製每個張量，並把四種 Conv1D（`c_attn`、`attn.c_proj`、`c_fc`、`mlp.c_proj`）轉置。

**Check · 檢查**: Same input ids, float32, `eval()`: the largest difference between your logits and the reference's is tiny (0.00012 here).\
同樣的輸入 id、float32、`eval()`：你的 logits 與參考的最大差距極小（這裡是 0.00012）。

**Watch out · 小心**: `attn.c_proj` is 768 × 768: copied without `.t()` it has the right shape and raises no error. The logits test is what catches it.\
`attn.c_proj` 是 768 × 768：漏了 `.t()` 形狀照樣對，不會報錯。抓到它的是 logits 比對。

### 11. Forward, then sample · 前向傳播，然後取樣

▶ [0:31:00](https://www.youtube.com/watch?v=l8pRSuU81PU&t=1860s) implementing the forward pass to get logits · ▶ [0:33:31](https://www.youtube.com/watch?v=l8pRSuU81PU&t=2011s) sampling init, prefix tokens, tokenization · ▶ [0:37:02](https://www.youtube.com/watch?v=l8pRSuU81PU&t=2222s) sampling loop

**Do · 做**: `forward(idx)` takes (B, T) ids and returns (B, T, vocab) logits. To sample: take `logits[:, -1, :]`, softmax, keep the top 50, draw with `torch.multinomial`, append, repeat.\
`forward(idx)` 接收 (B, T) 的 id，傳回 (B, T, vocab) 的 logits。取樣：取 `logits[:, -1, :]`、softmax、留前 50 個、用 `torch.multinomial` 抽一個、接上去，重複。

**Check · 檢查**: With the reference weights, "Hello, I'm a language model," continues in fluent English, like the reference's own samples.\
用參考權重，"Hello, I'm a language model," 會接上通順的英文，就像參考模型自己的樣本。

### 12. Pick the device, then move everything there · 選裝置，再把所有東西搬過去

▶ [0:41:47](https://www.youtube.com/watch?v=l8pRSuU81PU&t=2507s) sample, auto-detect the device

**Do · 做**: `device = "cuda"` if `torch.cuda.is_available()`, else `"mps"` on Apple silicon, else `"cpu"`. `model.to(device)` moves the parameters in place; a tensor needs `x = x.to(device)`, because `.to` returns a copy.\
有 `torch.cuda.is_available()` 就 `device = "cuda"`，Apple 晶片用 `"mps"`，否則 `"cpu"`。`model.to(device)` 原地搬參數；張量要寫 `x = x.to(device)`，因為 `.to` 傳回的是副本。

**Check · 檢查**: The first forward pass on the device runs; a tensor left behind fails at once (on CUDA a "same device" error; on Apple's mps one about placeholder storage).\
在裝置上的第一次前向傳播能跑；漏搬的張量會立刻報錯（CUDA 上是 "same device" 錯誤；Apple 的 mps 上是關於 placeholder storage 的錯誤）。

**Watch out · 小心**: A device can run and still be wrong: on this Mac, PyTorch 2.1.2 on `mps` gave the CPU's loss but wrong gradients. Compare one gradient against the CPU once.\
裝置能跑不代表算得對：在這部 Mac 上，PyTorch 2.1.2 用 `mps` 得出和 CPU 一樣的損失，梯度卻是錯的。至少一次拿一個梯度和 CPU 比對。

### 13. Batches x and y, and the loss at initialisation · 批次 x、y，以及初始損失

▶ [0:45:50](https://www.youtube.com/watch?v=l8pRSuU81PU&t=2750s) let’s train: data batches (B,T) → logits (B,T,C) · ▶ [0:52:53](https://www.youtube.com/watch?v=l8pRSuU81PU&t=3173s) cross entropy loss · first taught in Build GPT · BatchNorm, step 1 (makemore Part 3: fix the initial loss)

**Do · 做**: Take B·T + 1 tokens: `x = buf[:-1].view(B, T)`, `y = buf[1:].view(B, T)`. Fix the seed (`torch.manual_seed(1337)`) so runs can be compared, random-initialise the model and compute the first loss.\
取 B·T + 1 個 token：`x = buf[:-1].view(B, T)`、`y = buf[1:].view(B, T)`。固定種子（`torch.manual_seed(1337)`）以便比較，隨機初始化模型，算出第一個損失。

**Check · 檢查**: The first loss is close to −ln(1/V) = ln 50,257 = 10.82, an even guess (this model: 10.96).\
第一個損失接近 −ln(1/V) = ln 50,257 = 10.82，即平均地猜（這個模型：10.96）。

**Watch out · 小心**: Far above ln V means the random model is confidently wrong (initial weights too large), and the first steps are wasted shrinking logits.\
遠高於 ln V，表示隨機模型很自信地錯（初始權重太大），頭幾步都浪費在縮小 logits。

### 14. Overfit one batch · 過擬合一個批次

▶ [0:56:42](https://www.youtube.com/watch?v=l8pRSuU81PU&t=3402s) optimization loop: overfit a single batch · first taught in Build GPT · MLP, step 4 (makemore Part 2: overfit one batch, minibatches, a learning rate)

**Do · 做**: `optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)`, then 50 times on the same x, y: `zero_grad()`, `logits, loss = model(x, y)`, `loss.backward()`, `optimizer.step()`.\
`optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)`，然後在同一組 x、y 上做 50 次：`zero_grad()`、`logits, loss = model(x, y)`、`loss.backward()`、`optimizer.step()`。

**Check · 檢查**: The loss falls towards 0 (this model, B = 4, T = 32, on the CPU: 10.96 → 0.36). A model that cannot memorise one batch has a bug in the model, the loss or the loop.\
損失往 0 跌（這個模型，B = 4、T = 32、CPU：10.96 → 0.36）。連一個批次都背不起來，就是模型、損失或迴圈有錯。

**Watch out · 小心**: Forgetting `zero_grad()`: `backward()` adds into `.grad`, so every step would use the sum of all earlier gradients.\
忘了 `zero_grad()`：`backward()` 是加進 `.grad`，每一步就會用到之前所有梯度的總和。

### 15. A data loader: a fresh batch every step · 資料載入器：每步新的批次

▶ [1:02:00](https://www.youtube.com/watch?v=l8pRSuU81PU&t=3720s) data loader lite

**Do · 做**: `DataLoaderLite` tokenises the text once, hands out the next B·T + 1 tokens, moves on by B·T and wraps around at the end. Call `x, y = loader.next_batch()` inside the loop; the other four lines stay.\
`DataLoaderLite` 先把文字分詞一次，每次交出接下來的 B·T + 1 個 token，前進 B·T，讀完回到開頭。在迴圈裡呼叫 `x, y = loader.next_batch()`；其餘四行不變。

**Check · 檢查**: The loss falls fast, then slowly: the fast part is learning which tokens never occur and how often the others do (a guess that knows only the counts scores 6.32); this model was at 6.80 after 50 steps.\
損失先跌得快，後來變慢：快的部分是學會哪些 token 從不出現、其餘出現得多頻密（只知道次數的猜法是 6.32）；這個模型 50 步後是 6.80。

### 16. Share the embedding with the classifier · 嵌入表與分類器共用

▶ [1:06:14](https://www.youtube.com/watch?v=l8pRSuU81PU&t=3974s) parameter sharing wte and lm_head

**Do · 做**: `self.transformer.wte.weight = self.lm_head.weight`: one tensor for both.\
`self.transformer.wte.weight = self.lm_head.weight`：兩者共用一個張量。

**Check · 檢查**: `wte.weight.data_ptr() == lm_head.weight.data_ptr()`, and the count drops by the size of one table (38,597,376).\
`wte.weight.data_ptr() == lm_head.weight.data_ptr()`，參數數目少了一張表的大小（38,597,376）。

### 17. Initialise like GPT-2 · 照 GPT-2 的方法初始化

▶ [1:13:47](https://www.youtube.com/watch?v=l8pRSuU81PU&t=4427s) model initialization: std 0.02, residual init

**Do · 做**: Normal with std 0.02 for weights and embeddings, zeros for biases, and std 0.02 × (2·n_layer)^−0.5 for the two projections that add into the residual stream (`NANOGPT_SCALE_INIT`).\
權重和嵌入用標準差 0.02 的常態分佈，bias 設 0；加進殘差流的兩個投影（`NANOGPT_SCALE_INIT`）用 0.02 × (2·n_layer)^−0.5。

**Check · 檢查**: Measure the std of a residual projection after init: 0.00408 (0.02 × 0.204).\
初始化後量殘差投影的標準差：0.00408（0.02 × 0.204）。

## Section 2: make it fast, keep the loss · 第 2 部分：加速，損失不變

### 18. Measure before you speed anything up · 加速之前先量度

▶ [1:22:18](https://www.youtube.com/watch?v=l8pRSuU81PU&t=4938s) SECTION 2: Let’s make it fast. GPUs, mixed precision, 1000ms

**Do · 做**: Time each step with `torch.cuda.synchronize()` before reading the clock, and print ms per step and tokens per second (B·T / seconds). Use the largest nice B that fits, with T = 1,024.\
每步讀時間之前先 `torch.cuda.synchronize()`，印出每步毫秒數和每秒 token 數（B·T / 秒）。B 用放得下的最大整齊數，T = 1,024。

**Check · 檢查**: Steady numbers after the first few steps, which include warm-up. The video starts at about 1,000 ms a step on an A100.\
頭幾步含熱身，之後數字要穩定。影片在 A100 上起步約每步 1,000 毫秒。

**Watch out · 小心**: Without the synchronise, the clock measures how fast Python queues work for the GPU, not the work.\
不先同步，量到的是 Python 把工作排進 GPU 的速度，不是工作本身。

### 19. TF32, then bfloat16 · TF32，然後 bfloat16

▶ [1:28:14](https://www.youtube.com/watch?v=l8pRSuU81PU&t=5294s) Tensor Cores, timing the code, TF32 precision, 333ms · ▶ [1:39:38](https://www.youtube.com/watch?v=l8pRSuU81PU&t=5978s) float16, gradient scalers, bfloat16, 300ms

**Do · 做**: `torch.set_float32_matmul_precision('high')` lets matrix multiplications use TF32. Then wrap only the forward pass and the loss in `with torch.autocast(device_type=device_type, dtype=torch.bfloat16):`, with `device_type = "cuda" if device.startswith("cuda") else "cpu"` as in build-nanogpt; parameters and gradients stay float32. PyTorch 2.1.2's autocast does not accept `"mps"`.\
`torch.set_float32_matmul_precision('high')` 讓矩陣乘法用 TF32。然後只把前向傳播和損失包在 `with torch.autocast(device_type=device_type, dtype=torch.bfloat16):` 裡，`device_type = "cuda" if device.startswith("cuda") else "cpu"`，與 build-nanogpt 一樣；參數和梯度仍是 float32。PyTorch 2.1.2 的 autocast 不接受 `"mps"`。

**Check · 檢查**: The loss curve is unchanged and the step time falls (the chapter titles: 333 ms, then 300 ms).\
損失曲線不變，每步時間下降（章節標題：333 毫秒，然後 300 毫秒）。

**Watch out · 小心**: bfloat16 needs no gradient scaler; float16 does. A GPU without fast bfloat16 (a T4) needs float16 with `GradScaler`.\
bfloat16 不需要梯度縮放器，float16 需要。沒有快速 bfloat16 的 GPU（例如 T4）要用 float16 加 `GradScaler`。

### 20. torch.compile, flash attention, nice numbers · torch.compile、flash attention、整齊的數字

▶ [1:48:15](https://www.youtube.com/watch?v=l8pRSuU81PU&t=6495s) torch.compile, Python overhead, kernel fusion, 130ms · ▶ [2:00:18](https://www.youtube.com/watch?v=l8pRSuU81PU&t=7218s) flash attention, 96ms · ▶ [2:06:54](https://www.youtube.com/watch?v=l8pRSuU81PU&t=7614s) nice/ugly numbers. vocab size 50257 → 50304, 93ms

**Do · 做**: `model = torch.compile(model)`; replace the four attention lines with `F.scaled_dot_product_attention(q, k, v, is_causal=True)`; pad the vocabulary to 50,304, a multiple of 128.\
`model = torch.compile(model)`；把注意力的四行換成 `F.scaled_dot_product_attention(q, k, v, is_causal=True)`；把詞彙表補到 50,304，即 128 的倍數。

**Check · 檢查**: Flash attention gives the same output as the manual version (allclose), the logits become (B, T, 50,304), and the loss is unchanged while the step time falls (titles: 130, 96, 93 ms).\
flash attention 與手寫版本輸出相同（allclose），logits 變成 (B, T, 50,304)，損失不變而每步時間下降（標題：130、96、93 毫秒）。

**Watch out · 小心**: The first compiled step is slow (it compiles). build-nanogpt turns compile off because it interfered with HellaSwag and generation.\
第一個編譯過的步驟很慢（正在編譯）。build-nanogpt 把 compile 關掉，因為它干擾 HellaSwag 和生成。

## Section 3: train it like GPT-3 · 第 3 部分：照 GPT-3 的方法訓練

### 21. AdamW settings and gradient clipping · AdamW 設定與梯度裁剪

▶ [2:14:55](https://www.youtube.com/watch?v=l8pRSuU81PU&t=8095s) SECTION 3: hyperpamaters, AdamW, gradient clipping · first taught in Build GPT · BatchNorm, step 5 (makemore Part 3: activations, gradients, updates)

**Do · 做**: `betas=(0.9, 0.95), eps=1e-8`, and right after `loss.backward()`: `norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`. It returns the total norm before clipping, so print it every step: spikes still show.\
`betas=(0.9, 0.95), eps=1e-8`；在 `loss.backward()` 之後立刻 `norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`。它傳回的是裁剪之前的總 norm，所以每步印出來，飆升仍看得見。

**Check · 檢查**: The norm settles after a high start; a sudden spike later points to a bad batch or a learning rate that is too high.\
norm 起初偏高，之後穩定；後來突然飆升，表示批次有問題或學習率太高。

### 22. Learning rate: warm up, then cosine decay · 學習率：先熱身，再餘弦衰減

▶ [2:21:06](https://www.youtube.com/watch?v=l8pRSuU81PU&t=8466s) learning rate scheduler: warmup + cosine decay · first taught in Build GPT · MLP, step 4 (makemore Part 2: overfit one batch, minibatches, a learning rate)

**Do · 做**: Linear warm-up to max_lr 6e-4 over 715 steps, cosine decay to min_lr 6e-5 by step 19,073, then flat. Set the rate on every parameter group at every step.\
715 步內線性熱身到 max_lr 6e-4，到第 19,073 步餘弦衰減到 min_lr 6e-5，之後保持。每一步都為每個參數組設定學習率。

**Check · 檢查**: Plot `get_lr(it)` over all steps before the run: a ramp, one smooth fall, a floor.\
開跑前把 `get_lr(it)` 畫出來：一段斜坡、一段平滑下降、一個底。

### 23. Weight decay on the matrices only, fused AdamW · 只對矩陣做權重衰減，fused AdamW

▶ [2:26:21](https://www.youtube.com/watch?v=l8pRSuU81PU&t=8781s) batch size schedule, weight decay, FusedAdamW, 90ms

**Do · 做**: Two parameter groups: weight decay 0.1 where `p.dim() >= 2` (matmul weights, embeddings), 0 elsewhere (biases, LayerNorm). On CUDA, `fused=True`. The batch stays at 524,288 tokens; GPT-3 also ramps the batch size, which build-nanogpt skips.\
兩個參數組：`p.dim() >= 2` 的（矩陣乘法權重、嵌入）weight decay 0.1，其餘（bias、LayerNorm）為 0。在 CUDA 上 `fused=True`。批次固定為 524,288 個 token；GPT-3 還會逐步加大批次，build-nanogpt 略去了。

**Check · 檢查**: Print the two groups: 50 tensors decayed, 98 not (121,344 parameters).\
印出兩個組：50 tensors decayed, 98 not (121,344 parameters)。

### 24. Gradient accumulation for a 0.5M-token batch · 梯度累積，湊出 0.5M token 的批次

▶ [2:34:09](https://www.youtube.com/watch?v=l8pRSuU81PU&t=9249s) gradient accumulation

**Do · 做**: `grad_accum_steps = 524288 // (B * T * world_size)` (2^19 tokens). Run that many micro-batches, divide each loss by `grad_accum_steps` before `backward()`, then take one optimizer step.\
`grad_accum_steps = 524288 // (B * T * world_size)`（2^19 個 token）。跑這麼多個小批次，每個損失在 `backward()` 之前先除以 `grad_accum_steps`，然後才走一步優化。

**Check · 檢查**: On a toy net, the accumulated gradient equals the gradient of the whole batch (the study page measures the same rule across rows: 6.0e-08).\
在一個小網絡上，累積的梯度等於整批的梯度（研習頁量過同一規則套在各行上：6.0e-08）。

**Watch out · 小心**: Without the division the gradient is `grad_accum_steps` times too large: `cross_entropy` already averages, and accumulation adds.\
不除的話梯度大了 `grad_accum_steps` 倍：`cross_entropy` 已經取平均，累積則是相加。

### 25. Several GPUs with DDP · 用 DDP 跑多張 GPU

▶ [2:46:52](https://www.youtube.com/watch?v=l8pRSuU81PU&t=10012s) distributed data parallel (DDP)

**Do · 做**: `torchrun --standalone --nproc_per_node=8 train_gpt2.py`; `init_process_group(backend='nccl')`; read `RANK`, `LOCAL_RANK`, `WORLD_SIZE`; `model = DDP(model, device_ids=[local_rank])`. Each process starts its loader at `B*T*rank` and steps by `B*T*world_size`. Sync gradients only on the last micro-step (`require_backward_grad_sync`, set before the forward pass), average the printed loss with `dist.all_reduce`, and let rank 0 alone log and save.\
`torchrun --standalone --nproc_per_node=8 train_gpt2.py`；`init_process_group(backend='nccl')`；讀 `RANK`、`LOCAL_RANK`、`WORLD_SIZE`；`model = DDP(model, device_ids=[local_rank])`。每個程序的載入器從 `B*T*rank` 開始，每次前進 `B*T*world_size`。只在最後一個小步同步梯度（`require_backward_grad_sync`，要在前向傳播之前設定），印出的損失用 `dist.all_reduce` 取平均，只讓第 0 號程序記錄和存檔。

**Check · 檢查**: One GPU with 8× the accumulation and 8 GPUs give the same loss for the same tokens, up to floating-point noise.\
一張 GPU 配 8 倍累積，和 8 張 GPU，對同樣的 token 得到同樣的損失（只差浮點誤差）。

### 26. Split token IDs into shards · 把 token 編號分片

▶ [3:10:21](https://www.youtube.com/watch?v=l8pRSuU81PU&t=11421s)

**Do · 做**: Tokenise the 10B-token sample with GPT-2's tokenizer, an end-of-text token before every document, stored as uint16 in shards of 100M tokens; the first shard is the validation split.\
用 GPT-2 分詞器把 100 億 token 樣本分詞，每份文件前加一個 end-of-text token，以 uint16 存成每片 1 億 token 的分片；第一片是驗證集。

**Check · 檢查**: Every id is below 2^16, each shard has 100M tokens (the last fewer), and the loader moves from shard to shard.\
每個 id 都小於 2^16，每片 1 億個 token（最後一片較少），載入器能一片接一片讀下去。

### 27. Validation loss, samples, checkpoints · 驗證損失、樣本、檢查點

▶ [3:23:10](https://www.youtube.com/watch?v=l8pRSuU81PU&t=12190s) validation data split, validation loss, sampling revive · first taught in Build GPT · MLP, step 5 (makemore Part 2: train / dev / test)

**Do · 做**: Every 250 steps: the validation loss over 20 batches, and a few samples from a generator with its own seed. Every 5,000 steps: save the model `state_dict`, config, step and validation loss; add `optimizer.state_dict()` and the random states to resume exactly.\
每 250 步：在 20 個批次上算驗證損失，並用有自己種子的生成器取幾段樣本。每 5,000 步：存下模型 `state_dict`、設定、步數和驗證損失；要完全續訓，還要存 `optimizer.state_dict()` 和隨機狀態。

**Check · 檢查**: Validation loss follows the training loss; a widening gap means the model is memorising. Samples get more readable over time.\
驗證損失跟着訓練損失走；差距越拉越大表示模型在死記。樣本隨時間越來越通順。

### 28. HellaSwag, scored the same way for every model · HellaSwag：每個模型都用同一方法評分

▶ [3:28:23](https://www.youtube.com/watch?v=l8pRSuU81PU&t=12503s) evaluation: HellaSwag, starting the run

**Do · 做**: For each of the 10,042 validation examples, append each of the 4 endings to the context, compute the average loss over the ending's tokens only (a mask), and pick the ending with the lowest loss.\
10,042 個驗證例子，每個都把 4 個結尾分別接在上下文後面，只在結尾的 token 上（用遮罩）算平均損失，選損失最低的那個結尾。

**Check · 檢查**: Run it on OpenAI's GPT-2 first: about 29.5% (build-nanogpt's script, completion style). Only then trust your own model's score; GPT-3's paper gives 33.7% for its smallest model, GPT-3 Small.\
先在 OpenAI 的 GPT-2 上跑：約 29.5%（build-nanogpt 的腳本，completion 式）。之後才相信自己模型的分數；GPT-3 論文中最小的 GPT-3 Small 是 33.7%。

## On rented GPUs: the run, for whichever machine you get · 租 GPU 來跑：無論租到哪種機器

### 29. Pick the machine: GPU memory sets B, the number of GPUs sets the micro-steps · 選機器：GPU 記憶體決定 B，GPU 數量決定小步數

Beyond the video: our own run on rented GPUs (Vast.ai, 2 × A100 80 GB) · 影片之外：我們自己在租來的 GPU 上的訓練（Vast.ai，2 × A100 80 GB）

**Do · 做**: Every machine trains on the same 524,288 tokens per update; only the split changes. B rows of 1,024 tokens must fit on one GPU: B = 64 fits an 80 GB A100 or H100, as in the video. On a smaller card start lower and halve B until the first steps run without `CUDA out of memory`; more micro-steps make up the difference, so the loss curve stays the same and only the time grows. More GPUs divide the time, with the same code from 1 GPU to 8. Rent on-demand, not interruptible: an interruptible machine can be taken away mid-run.\
每台機器每次更新都用同樣的 524,288 個 token 訓練；改變的只是怎麼分。B 行、每行 1,024 個 token 要放得進一張 GPU：B = 64 放得進 80 GB 的 A100 或 H100，影片就是這樣。卡比較小就從小一點開始，把 B 減半，直到最初幾步不出現 `CUDA out of memory`；多出來的小步數補足差額，所以損失曲線不變，只是時間變長。GPU 越多時間越短，從 1 張到 8 張都是同一份程式。租 on-demand，不要 interruptible：interruptible 的機器可能在訓練途中被收回。

**Check · 檢查**: At launch `train_gpt2.py` prints the split it uses, e.g. `2 rank(s) on cuda, 4 micro-step(s) of 64 x 1024 per rank, compile True`; the code above prints 32, 8, 4 and 1 micro-steps for the four machines.\
開跑時 `train_gpt2.py` 會印出它用的分法，例如 `2 rank(s) on cuda, 4 micro-step(s) of 64 x 1024 per rank, compile True`；上面的程式對四種機器印出 32、8、4、1 個小步。

**Watch out · 小心**: B = 16 for a 24 GB card is a first guess, not a measurement: halve it again if the first steps run out of memory.\
24 GB 的卡用 B = 16 只是起點，不是實測：最初幾步記憶體不夠就再減半。

```python
# the same 524,288 tokens (2**19) per update on every machine; only how they are split changes
for machine, gpus, B in [("1 x 24 GB card, B a first guess", 1, 16), ("1 x A100 80 GB", 1, 64),
                         ("2 x A100 80 GB, our run", 2, 64), ("8 x A100 80 GB, the video", 8, 64)]:
    print(f"{machine}: {524288 // (B * 1024 * gpus)} micro-step(s) of {B} x 1024 per GPU")
```

### 30. Make the data on the rented machine, not on your laptop · 資料在租來的機器上準備，不經過筆電

Beyond the video: our own run on rented GPUs (Vast.ai, 2 × A100 80 GB) · 影片之外：我們自己在租來的 GPU 上的訓練（Vast.ai，2 × A100 80 GB）

**Do · 做**: FineWeb-Edu's 10B-token sample is 14 parquet files, 28.5 GB. `prep_fineweb.py` downloads them from Hugging Face one at a time on the rented machine, turns each document into GPT-2 tokens with <|endoftext|> in front, fills shards of 100M tokens (shard 0 is validation) and deletes each parquet file once it is read. The disk holds one 2.2 GB file besides about 20 GB of shards.\
FineWeb-Edu 的 100 億 token 樣本是 14 個 parquet 檔，28.5 GB。`prep_fineweb.py` 在租來的機器上逐個從 Hugging Face 下載，把每篇文件變成 GPT-2 token、前面加 <|endoftext|>，填進每片 1 億 token 的分片（第 0 片是驗證用），每個 parquet 讀完就刪掉。磁碟上除了約 20 GB 的分片，只會多一個 2.2 GB 的檔案。

**Check · 檢查**: It prints `14 parquet files in HuggingFaceFW/fineweb-edu/sample/10BT/`, then a `file i/14 done` line per file, and ends with `done: N shards in edu_fineweb10B` (about 100).\
它先印出 `14 parquet files in HuggingFaceFW/fineweb-edu/sample/10BT/`，每個檔一行 `file i/14 done`，最後是 `done: N shards in edu_fineweb10B`（約 100）。

**Watch out · 小心**: Choose the disk before renting: on Vast.ai it cannot grow later. Our run orders 80 GB.\
租之前就要選好磁碟：Vast.ai 的磁碟之後不能加大。我們這次租 80 GB。

```python
with mp.Pool(max(1, os.cpu_count() // 2)) as pool:
    for i, name in enumerate(files):
        path = hf_hub_download(REPO, name, repo_type="dataset", local_dir=args.tmp)
        process(path, writer, pool)
        os.remove(os.path.realpath(path))  # old huggingface_hub versions leave a link to a cached copy
        print(f"file {i + 1}/{len(files)} done; {writer.index} shards written", flush=True)
```

### 31. Save often, so a crash costs minutes, not the run · 常常存檔，當機只損失幾分鐘，不是整次訓練

Beyond the video: our own run on rented GPUs (Vast.ai, 2 × A100 80 GB) · 影片之外：我們自己在租來的 GPU 上的訓練（Vast.ai，2 × A100 80 GB）

**Do · 做**: Every 1,000 steps rank 0 writes the model, AdamW's two running averages, the step, every rank's random-number state and the loader's position to a `.tmp` file, then renames it, so a crash while saving leaves the last good file. `--resume log/model_NNNNN.pt` loads all of it and continues exactly where that file was written. A fresh start refuses to overwrite an existing `log.txt`.\
每 1,000 步，第 0 號程序把模型、AdamW 的兩個移動平均、步數、每個程序的隨機數狀態和載入器的位置寫進 `.tmp` 檔，再改名，所以存檔途中當機也會留下上一個完好的檔。`--resume log/model_NNNNN.pt` 全部載入，從那個檔寫下的地方準確接下去。重新開始時，如果 `log.txt` 已存在，程式會拒絕覆蓋。

**Check · 檢查**: `python test_train.py` (on a CPU): a run stopped and resumed gives the same losses as one straight run, on 1 and on 2 ranks, and resuming without the optimizer or the loader state is caught as different.\
`python test_train.py`（在 CPU 上）：停下再接續的訓練，損失與一口氣跑完的完全相同，1 個和 2 個程序都是；不帶優化器或載入器狀態接續，會被抓出不同。

**Watch out · 小心**: Without AdamW's averages the resumed run takes different steps from the one it replaces: the file is about three times the weights, and it is worth it.\
沒有 AdamW 的移動平均，接續的訓練走的步會和原本的不同：檔案約是權重的三倍大，值得。

```python
torch.save(dict(model=raw.state_dict(), config=raw.config, step=step, val_loss=val_loss, optimizer=opt.state_dict(),
                rng=rngs, loader=train.state(), args=vars(args)), path + ".tmp")
os.replace(path + ".tmp", path)  # a crash while saving leaves the last good file
...
raw.load_state_dict(ck["model"])
opt.load_state_dict(ck["optimizer"])
train.load_state(ck["loader"])
```

### 32. Know the bill before it is spent · 錢花掉之前先知道帳單

Beyond the video: our own run on rented GPUs (Vast.ai, 2 × A100 80 GB) · 影片之外：我們自己在租來的 GPU 上的訓練（Vast.ai，2 × A100 80 GB）

**Do · 做**: After 100 steps the run measures its own speed and prints a COST GUARD line: hours from renting to destroying (the machine's age before the launch, the training and evaluations still to come, and an hour to finish), the cost at your price per GPU-hour, and whether it stays within the budget. It repeats every 1,000 steps. If it says OVER, stop with the last checkpoint kept, and decide.\
跑了 100 步之後，程式量自己的速度，印出一行 COST GUARD：從租機到銷毀的時數（開跑前機器已開了多久、還要跑的訓練和評估，以及收尾的一小時）、照你每 GPU 小時的價格算出的費用，以及有沒有超出預算。之後每 1,000 步再印一次。寫 OVER 的話，保留最後一個 checkpoint 停下來，再決定。

**Check · 檢查**: In the first hour, compare the line with Vast.ai's billing page: the two should tell the same story.\
第一個小時內，把這一行和 Vast.ai 的帳單頁對照：兩者應該一致。

```python
def projection(step_secs, eval_secs, steps_left, evals_left, elapsed_h, setup_h, gpus, usd_per_gpu_hour=None):
    """Hours from renting to the end of training, and their cost in US dollars (None without a price)."""
    hours = setup_h + elapsed_h + (steps_left * step_secs + evals_left * eval_secs) / 3600
    return hours, None if usd_per_gpu_hour is None else hours * gpus * usd_per_gpu_hour
```

### 33. Prove the machine in minutes, then launch · 先用幾分鐘證明機器沒問題，再正式開跑

Beyond the video: our own run on rented GPUs (Vast.ai, 2 × A100 80 GB) · 影片之外：我們自己在租來的 GPU 上的訓練（Vast.ai，2 × A100 80 GB）

**Do · 做**: Three cheap runs before the real one. `nvidia-smi` lists the GPUs. `ddp_demo.py` proves they can talk to each other (NCCL). A 30-step smoke run proves compile, DDP, evaluation, checkpoints and the cost line together. Then launch inside `tmux`, so the run survives a dropped connection. `--nproc_per_node` is the number of GPUs: 1, 2 or 8, nothing else changes.\
正式開跑前先做三個便宜的測試。`nvidia-smi` 列出 GPU。`ddp_demo.py` 證明它們能互相溝通（NCCL）。30 步的 smoke test 一次證明 compile、DDP、評估、checkpoint 和費用那一行。然後在 `tmux` 裡開跑，連線斷了訓練也不會停。`--nproc_per_node` 就是 GPU 的數量：1、2 或 8，其他都不用改。

**Check · 檢查**: The demo prints `DDP=True rank=…` once per GPU; the smoke run writes checkpoints in `log_smoke` and prints a COST GUARD line; the real run then prints one line per step with its ms and tokens per second.\
demo 每張 GPU 印一行 `DDP=True rank=…`；smoke test 在 `log_smoke` 寫出 checkpoint，並印出一行 COST GUARD；正式訓練之後每步印一行，附毫秒數和每秒 token 數。

**Watch out · 小心**: Give the real run its own `log` folder: `train_gpt2.py` refuses to overwrite an existing `log.txt` without `--resume`.\
正式訓練要用自己的 `log` 資料夾：沒有 `--resume` 時，`train_gpt2.py` 不會覆蓋已存在的 `log.txt`。

```bash
nvidia-smi
torchrun --standalone --nproc_per_node=2 ddp_demo.py
torchrun --standalone --nproc_per_node=2 train_gpt2.py --usd-per-gpu-hour 0.80 --max-steps 30 --warmup-steps 10 --eval-every 10 --ckpt-every 20 --keep-every 10 --guard-step 20 --log-dir log_smoke
tmux new -s train
torchrun --standalone --nproc_per_node=2 train_gpt2.py --usd-per-gpu-hour 0.80 2>&1 | tee -a run.out
```

### 34. Copy the model off, then destroy the machine · 把模型拿走，再銷毀機器

Beyond the video: our own run on rented GPUs (Vast.ai, 2 × A100 80 GB) · 影片之外：我們自己在租來的 GPU 上的訓練（Vast.ai，2 × A100 80 GB）

**Do · 做**: After the last step is saved, `export_hf.py` writes the model without the optimizer (`model.safetensors`, 0.548 GB), `config.json`, `log.txt` and a model card. `hf upload --private` sends them to your own Hugging Face repo, and its sha256 must match the local one. Copy only `log.txt` to your laptop. Then destroy the instance (a stopped instance still bills its disk) and check on the billing page that the charges stopped.\
最後一步存好之後，`export_hf.py` 寫出不含優化器的模型（`model.safetensors`，0.548 GB）、`config.json`、`log.txt` 和一份 model card。`hf upload --private` 把它們傳到你自己的 Hugging Face repo，那邊的 sha256 必須和本機的相同。筆電上只拿回 `log.txt`。然後銷毀（Destroy）機器（只是停止的機器仍會收磁碟的錢），並在帳單頁確認不再扣款。

**Check · 檢查**: The repo shows four files and a Private badge; after Destroy the instance is gone from the console and the balance stops falling.\
repo 有四個檔案和 Private 標記；Destroy 之後，機器從主控台消失，餘額不再減少。

**Watch out · 小心**: A token pasted on someone else's machine: delete it on Hugging Face as soon as the sha256 lines match.\
token 貼過在別人的機器上：兩行 sha256 一相同，就到 Hugging Face 刪掉它。

```bash
python export_hf.py log/model_19073.pt --repo NAME/REPO
hf upload NAME/REPO hf_export . --private
sha256sum hf_export/model.safetensors
```

## Section 4: the run and the comparison · 第 4 部分：正式訓練與比較

### 35. Train, then compare against the reference · 訓練，然後與參考模型比較

▶ [3:43:05](https://www.youtube.com/watch?v=l8pRSuU81PU&t=13385s) SECTION 4: results in the morning! GPT-2, GPT-3 repro · ▶ [3:56:21](https://www.youtube.com/watch?v=l8pRSuU81PU&t=14181s) shoutout to llm.c, equivalent but faster code in raw C/CUDA

**Do · 做**: Run 19,073 steps (10B tokens, one epoch; the video later runs 4 epochs, about 40B). Plot training loss, validation loss and HellaSwag against OpenAI's GPT-2 124M on the same validation shard (it scores 3.2924 there, in build-nanogpt's plot).\
跑 19,073 步（100 億 token，一個 epoch；片中之後跑了 4 個 epoch，約 400 億）。把訓練損失、驗證損失和 HellaSwag 畫出來，在同一個驗證片上與 OpenAI 的 GPT-2 124M 比較（build-nanogpt 的圖中，它在那裡的驗證損失是 3.2924）。

**Check · 檢查**: Compare only numbers made by the same code on the same data; a loss on this validation split cannot be compared with GPT-2's loss on its own WebText.\
只比較同一程式、同一資料算出的數字；這份驗證集的損失不能拿去和 GPT-2 在它自己 WebText 上的損失比。

## Beyond the video: the same checks on another open-weight model · 片外：在另一個開放權重模型上做同樣的檢查

### 36. Read the reference without downloading the weights · 不下載權重，先讀參考模型

beyond the video · 影片之外

**Do · 做**: `cfg = AutoConfig.from_pretrained(name)`, then `with torch.device("meta"): ref = AutoModelForCausalLM.from_config(cfg)`. Only the config downloads; list every (name, shape) and `ref.num_parameters()`. Some models need you to accept their licence on Hugging Face first; models with their own code also need `trust_remote_code=True`, which runs that code, so read it first.\
`cfg = AutoConfig.from_pretrained(name)`，然後 `with torch.device("meta"): ref = AutoModelForCausalLM.from_config(cfg)`。只會下載設定檔；列出每個（名稱，形狀）和 `ref.num_parameters()`。有些模型要先在 Hugging Face 上接受授權；自帶程式碼的模型還需要 `trust_remote_code=True`，這會執行它的程式碼，所以先讀一遍。

**Check · 檢查**: You have the reference's names, shapes and count before writing a line, as in the first step for GPT-2.\
還沒寫程式就已有參考模型的名稱、形狀和總數，就像 GPT-2 的第一步。

### 37. List what differs from GPT-2, and test each piece alone · 列出與 GPT-2 的不同，逐件單獨測試

beyond the video · 影片之外

**Do · 做**: Write down each difference: the norm (LayerNorm or RMSNorm), positions (a learned `wpe` table or rotary embeddings inside attention), the MLP (GELU, or a gated MLP with gate, up and down), attention (key and value heads shared across query heads), biases, `tie_word_embeddings`, the vocabulary size. Build each as its own module.\
逐項寫下不同：正規化（LayerNorm 或 RMSNorm）、位置（學來的 `wpe` 表，或注意力裡的旋轉位置編碼）、MLP（GELU，或帶 gate、up、down 的閘控 MLP）、注意力（多個查詢頭共用鍵和值的頭）、bias、`tie_word_embeddings`、詞彙表大小。每項做成獨立模組。

**Check · 檢查**: Each of your modules, given the reference module's weights and the same input, returns the same output: the same kind of test the study page ran between two attention modules with shared weights (difference 0).\
每個模組拿參考模組的權重、同樣的輸入，輸出相同：研習頁在兩個共用權重的注意力模組之間做過同類測試（差距 0）。

### 38. Map the names, transpose only where needed · 對應名稱，只在需要時轉置

beyond the video · 影片之外

**Do · 做**: Load the real reference now (this downloads the weights): `ref = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)`. Use the reference's names where you can and a mapping where you cannot. Transpose only weights the reference stores differently from `nn.Linear` (out, in); GPT-2's Conv1D is the odd one, and most newer Hugging Face models use `nn.Linear`. Skip buffers such as masks and rotary frequencies.\
現在載入真正的參考模型（會下載權重）：`ref = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)`。能用參考名稱就用，不能的就寫對應表。只轉置那些參考模型存法與 `nn.Linear`（out, in）不同的權重；GPT-2 的 Conv1D 是特例，多數較新的 Hugging Face 模型都用 `nn.Linear`。跳過遮罩、旋轉頻率之類的緩衝區。

**Check · 檢查**: Every reference key is used exactly once, every shape matches, and nothing is left over on either side.\
每個參考鍵恰好用一次，每個形狀都對上，兩邊都沒有剩下的。

### 39. Logits, layer by layer if needed, then generation · 比對 logits，必要時逐層，再比生成

beyond the video · 影片之外

**Do · 做**: Same ids, float32, `eval()` on both: compare the logits. If they differ, call the reference with `output_hidden_states=True`: entry 0 is the embedding output and entry i the output of block i − 1, except the last entry, which already has the final norm applied, so compare it with your final-norm output. The first entry that differs points at the layer to fix. Then compare greedy generation: `ref.generate(ids, do_sample=False, max_new_tokens=20, repetition_penalty=1.0)`, passing every setting explicitly, because the checkpoint's own generation config can add some (a repetition penalty, for one).\
兩邊都用同樣的 id、float32、`eval()`：比對 logits。有差距的話，用 `output_hidden_states=True` 呼叫參考模型：第 0 項是嵌入的輸出，第 i 項是第 i − 1 個 block 的輸出，但最後一項已經套用了最後的正規化，要拿它和你的最終正規化輸出比。第一個出現差距的項，指出要修的那一層。然後比貪婪生成：`ref.generate(ids, do_sample=False, max_new_tokens=20, repetition_penalty=1.0)`，每個設定都明確寫出，因為 checkpoint 自帶的生成設定可能加入其他設定（例如重複懲罰）。

**Check · 檢查**: The logit difference is tiny, like GPT-2's 0.00012, and the greedy tokens are identical, up to where either stops at an end-of-text token. From here, follow Section 1 again from the loss at initialisation.\
logits 差距極小，像 GPT-2 的 0.00012，貪婪生成的 token 完全相同（直到任一方遇到 end-of-text 停下為止）。之後從「初始損失」那一步起重走第 1 部分。

## Karpathy's checks, in one list · Karpathy 的檢查清單

| check · 檢查 | passes when · 通過條件 | this model · 這個模型 |
|---|---|---|
| Count the parameters · 數參數 | equal to the reference's · 等於參考模型 | 124,439,808 |
| Same names and shapes · 名稱與形狀相同 | every key, with the known transposes · 每個鍵都對上（已知的轉置計算在內） | 149 keys, 48 transposed |
| Logits against the reference · logits 對比參考模型 | a tiny maximum difference · 最大差距極小 | 0.00012 |
| Shapes at every reshape · 每次改形狀都對 | measured shape equals the declared one · 量到的形狀等於宣告的 | the Shape boxes |
| Loss at initialisation · 初始損失 | close to ln V · 接近 ln V | 10.82 expected, 10.96 measured |
| Overfit one batch · 過擬合一個批次 | the loss goes towards 0 · 損失往 0 跌 | 10.96 → 0.36 in 50 steps |
| Fixed seeds · 固定種子 | two runs of the same code agree, up to small floating-point noise on GPUs · 同一程式跑兩次結果一致（GPU 上只差微小浮點誤差） | torch.manual_seed(1337) |
| Look inside the network · 看網絡內部 | no saturated units; update-to-data ratio near 10⁻³; a steady gradient norm · 沒有飽和單元；更新與數據比約 10⁻³；梯度 norm 穩定 | the gradient norm clip_grad_norm_ returns (before clipping) |
| Choose the learning rate deliberately · 刻意選學習率 | a sweep, or a known schedule · 掃描，或用已知的排程 | GPT-3's: 6e-4, warm-up, cosine |
| Hold out validation data · 保留驗證資料 | train and validation loss stay close · 訓練與驗證損失保持接近 | every 250 steps |
| Time honestly · 誠實計時 | synchronise before reading the clock · 讀時間前先同步 | ms per step, tokens per second |
| A speed-up must not change the loss · 加速不可改變損失 | the same loss curve within TF32 and bfloat16 noise, less time · 損失曲線在 TF32、bfloat16 誤差內相同，時間更少 | every Section 2 change |
| Accumulation equals a big batch · 累積等於大批次 | the same gradient · 梯度相同 | 6.0e-08 |
| Evaluate the reference first · 先評估參考模型 | your eval reproduces the reference's known score with the same scoring · 你的評估以同樣評分方法重現參考模型的已知分數 | OpenAI's GPT-2 on HellaSwag: about 29.5% with build-nanogpt's scoring (31.1% in the Eleuther harness, scored differently) |
| Read samples along the way · 途中讀樣本 | text gets more readable · 文字越來越通順 | every 250 steps |
