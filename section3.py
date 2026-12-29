"""Training settings from Section 3. The small CPU run uses invented IDs, no downloads."""
import inspect
import math
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from gpt2_model import GPT, GPTConfig, DataLoaderLite

TOTAL = 2**19
WARMUP, STEPS = 375_000_000 // TOTAL, 10_000_000_000 // TOTAL
PEAK, FLOOR = 6e-4, 6e-5


def adam_steps(gradients, beta2=.95):
    # Isolate the two moments on a scalar, without decay.
    w = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
    opt = torch.optim.AdamW([w], lr=PEAK, betas=(.9, beta2), eps=1e-8, weight_decay=0.)
    rows = []
    for g in gradients:
        w.grad = torch.full_like(w, g)
        opt.step()
        rows.append(dict(g=g, m=opt.state[w]["exp_avg"].item(), v=opt.state[w]["exp_avg_sq"].item(), w=w.item()))
    return rows


def clip_pair(a, b):
    params = [torch.nn.Parameter(torch.zeros(1, dtype=torch.float64)) for _ in range(2)]
    for p, g in zip(params, (a, b)):
        p.grad = torch.full_like(p, g)
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    return norm.item(), [p.grad.item() for p in params]


def get_lr(step, schedule="cosine", warmup=WARMUP, peak=PEAK, floor=FLOOR, steps=STEPS):
    """Step counts completed optimizer updates. Setting warmup to zero starts at peak. steps: the run's length."""
    if schedule not in ("constant", "linear", "cosine", "exponential"):
        raise ValueError(schedule)
    if step < 0 or not 0 <= warmup < steps or not 0 < floor <= peak:
        raise ValueError("Check step, warmup and 0 < floor <= peak.")
    if step < warmup:
        return peak * (step + 1) / warmup
    t = min(1., (step - warmup) / (steps - warmup))
    if schedule == "constant":
        return peak
    if schedule == "linear":
        return peak + (floor - peak) * t
    if schedule == "exponential":
        return peak * (floor / peak) ** t
    return floor + (peak - floor) * (1 + math.cos(math.pi * t)) / 2


def groups(model):
    params = [p for p in model.parameters() if p.requires_grad]
    return [dict(params=[p for p in params if p.dim() >= 2], weight_decay=.1),
            dict(params=[p for p in params if p.dim() < 2], weight_decay=0.)]


def optimizer(model):
    fused = next(model.parameters()).is_cuda and "fused" in inspect.signature(torch.optim.AdamW).parameters
    return torch.optim.AdamW(groups(model), lr=PEAK, betas=(.9, .95), eps=1e-8, **({"fused": True} if fused else {}))


def decay_example():
    """Isolate one CPU AdamW step with fresh moments and unit entries."""
    params = torch.nn.ParameterList([torch.ones(shape, dtype=torch.float64) for shape in [(1, 1), (1,), (1, 1)]])
    opt = optimizer(params)
    matrix, bias, skipped = params
    matrix.grad = torch.zeros_like(matrix)
    bias.grad = torch.zeros_like(bias)
    # Leave the second matrix at grad=None. PyTorch skips this parameter.
    opt.step()
    return dict(lr=opt.param_groups[0]["lr"], wd=opt.param_groups[0]["weight_decay"],
                matrix=matrix.item(), bias=bias.item(), skipped=skipped.item())


def accum_steps(B, T, world_size):
    if min(B, T, world_size) <= 0 or TOTAL % (B * T * world_size):
        raise ValueError("The target must contain a whole number of micro-batches per rank.")
    return TOTAL // (B * T * world_size)


def mse_comparison():
    net = torch.nn.Linear(16, 1, bias=False, dtype=torch.float64)
    x = torch.randn(4, 16, dtype=torch.float64)
    y = torch.randn(4, 1, dtype=torch.float64)
    K = len(x)

    # A. One batch. MSE averages over all four examples.
    loss = F.mse_loss(net(x), y)
    loss.backward()
    full = loss.item(), net.weight.grad.clone()

    # B. One example per backward. Keep the same weights.
    def split(divisor):
        net.zero_grad(set_to_none=True)
        total = 0.0
        for i in range(K):
            loss = F.mse_loss(net(x[i]), y[i]) / divisor
            total += loss.item()
            loss.backward()
        return total, net.weight.grad.clone()

    return full, split(1), split(K)


def accumulation_example():
    """Compare one mean loss with four backward calls on the same four targets."""
    targets = torch.tensor([0., 2., -2., 1.5], dtype=torch.float64)
    runs = {}
    for mode in ("full", "split", "sum", "clear"):
        params = torch.nn.ParameterList([torch.ones((1, 1), dtype=targets.dtype)])
        w = params[0]
        opt = optimizer(params)
        rows = []

        def record(stage):
            state = opt.state.get(w, {})
            rows.append(dict(stage=stage, grad=None if w.grad is None else w.grad.item(),
                             w=w.item(), steps=int(state["step"]) if state else 0,
                             m=state["exp_avg"].item() if state else None,
                             v=state["exp_avg_sq"].item() if state else None))

        opt.zero_grad(set_to_none=True)
        record("start")
        batches = [targets] if mode == "full" else targets.split(1)
        for i, y in enumerate(batches):
            if mode == "clear":
                opt.zero_grad(set_to_none=True)  # deliberate mistake, discards earlier contributions
            loss = (w - y).square().mean()
            divisor = 1 if mode == "sum" else len(batches)
            (loss / divisor).backward()
            record(f"backward {i + 1}")
        torch.nn.utils.clip_grad_norm_(params.parameters(), 1.)
        record("clip")
        opt.step()
        record("step")
        opt.zero_grad(set_to_none=True)
        record("next zero_grad")
        runs[mode] = rows
    return dict(targets=targets.tolist(), runs=runs)


def rank_window(rank, world_size, B, T, micro):
    start = (micro * world_size + rank) * B * T
    return start, start + B * T  # input interval [start, stop), with one extra token for y


def lecture_backward(model, batches, flag_before_forward=True):
    """The lecture's sync flag. DDP reads it in forward too, so set it before the forward pass."""
    for i, (x, y) in enumerate(batches):
        last = i + 1 == len(batches)
        if flag_before_forward:
            model.require_backward_grad_sync = last  # build-nanogpt's placement, "added after video"
        _, loss = model(x, y)
        loss = loss / len(batches)
        if not flag_before_forward:
            model.require_backward_grad_sync = last  # the video's placement: forward already read the old value,
            # so only micro-step 0 (True left over from the last update) is averaged; the other K - 1 stay local
        loss.backward()


def train_step(model, opt, batches, step):
    """Each micro-batch has the same number of targets. DDP averages gradients across ranks."""
    model.train()
    opt.zero_grad(set_to_none=True)
    total = torch.zeros((), device=batches[0][0].device)
    distributed = isinstance(model, DDP)
    for i, (x, y) in enumerate(batches):
        defer = distributed and i + 1 < len(batches)
        with model.no_sync() if defer else nullcontext():
            _, loss = model(x, y)
            loss = loss / len(batches)
            total += loss.detach()
            loss.backward()
    if distributed:
        # The lecture uses ReduceOp.AVG, which only NCCL supports; Gloo (the CPU demo) needs SUM, then divide.
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        total /= dist.get_world_size()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    lr = get_lr(step)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.step()
    return dict(loss=total.item(), norm=norm.item(), lr=lr)


def example():
    # A tiny vocabulary. Reserve ID 0 as the document boundary and keep shard zero for validation.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1337)
        model = GPT(GPTConfig(block_size=8, vocab_size=8, n_layer=1, n_head=2, n_embd=16))
    ids = [t for first in (5, 6, 1, 2, 3, 4) for t in [0, first, 2, 3, 4, 2, 3, 4, 1]]
    shards = np.array(ids, dtype=np.uint16).reshape(3, 18)
    def pairs(shard):
        loader = DataLoaderLite(torch.tensor(shard.astype(np.int64)), 1, 8)
        return [loader.next_batch(), loader.next_batch()]
    return model, pairs(shards[1]) + pairs(shards[2]), pairs(shards[0])


@torch.no_grad()
def validate(model, batches):
    model.eval()
    return torch.stack([model(x, y)[1] for x, y in batches]).mean().item()


def ending_losses(logits, tokens, mask):
    targets, valid = tokens[:, 1:], mask[:, 1:]
    lengths = valid.sum(dim=1)
    if (lengths == 0).any():
        raise ValueError("Each option needs a scored token.")
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
    return (loss.view_as(targets) * valid).sum(dim=1) / lengths


def run_example():
    model, train, held_out = example()
    opt = optimizer(model)
    rows = []
    for step in range(8):
        val = validate(model, held_out)
        rows.append(dict(step=step, validation=val, **train_step(model, opt, train, step)))
    after = validate(model, held_out)
    with torch.no_grad():
        # Common prefix [0, 1], different endings and right padding. A separate generator leaves training RNG alone.
        tokens = torch.tensor([[0, 1, 2, 3, 4], [0, 1, 3, 4, 0], [0, 1, 5, 0, 0], [0, 1, 6, 2, 0]])
        mask = tokens.ne(0)
        mask[:, :2] = False
        logits, _ = model(tokens)
        scores = ending_losses(logits, tokens, mask)
        rng = torch.Generator().manual_seed(42)
        sample = torch.multinomial(logits[0, 1].softmax(-1), 1, generator=rng).item()
    return dict(rows=rows, after=after, sample=sample, scores=scores.tolist(),
                endings=[row[keep].tolist() for row, keep in zip(tokens, mask)])


if __name__ == "__main__":
    print(run_example())
