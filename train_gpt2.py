"""Pre-train GPT-2 (124M) on 10B FineWeb-Edu tokens: the video's final run (Sections 2-4), on this repository's model,
plus three things a paid run needs.

1. Resume-safe checkpoints: model, optimizer (AdamW's m and v), each rank's CPU and CUDA RNG, the step, and the train
   loader's shard and position. `--resume log/model_NNNNN.pt` continues exactly where that file was written.
2. Compiled training, uncompiled evaluation. The video turned torch.compile off for the whole run because it broke
   HellaSwag and sampling (3:27:29, 3:38:45). Here only the training forward and backward run compiled; validation,
   HellaSwag and samples call the same weights through the plain module, so compile never sees their shapes.
3. A cost guard: after --guard-step steps it prints the measured tokens per second, the projected hours and, from
   --usd-per-gpu-hour, the projected cost, then again every 1,000 steps.

  python prep_fineweb.py && python hellaswag_eval.py --download      # data, once
  torchrun --standalone --nproc_per_node=2 train_gpt2.py --usd-per-gpu-hour 0.80
  torchrun --standalone --nproc_per_node=2 train_gpt2.py --usd-per-gpu-hour 0.80 --resume log/model_05000.pt
"""
import argparse
import glob
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from gpt2_model import GPT, GPTConfig, generate_topk
from section3 import get_lr, optimizer as make_optimizer


class ShardLoader:
    """Rank r reads the window base + r*B*T of the current shard, and all ranks move to the next shard together, so one
    (shard, base) pair describes every rank and is all the checkpoint needs. (The video's loader lets each rank check
    its own position, so ranks can change shard at different steps.)"""

    def __init__(self, data_dir, split, B, T, rank=0, world=1):
        # a shard must hold one window for every rank; prep's last train shard can be shorter, so it is skipped
        self.files = [f for f in sorted(glob.glob(os.path.join(data_dir, f"*_{split}_*.npy")))
                      if len(np.load(f, mmap_mode="r")) > B * T * world]
        assert self.files, f"no {split} shards in {data_dir}"
        self.B, self.T, self.rank, self.world = B, T, rank, world
        self.load_state(dict(shard=0, base=0))

    def load_state(self, state):
        if state["shard"] != getattr(self, "shard", None):
            self.tokens = torch.from_numpy(np.load(self.files[state["shard"]]).astype(np.int64))
        self.shard, self.base = state["shard"], state["base"]

    def state(self):
        return dict(shard=self.shard, base=self.base)

    def next_batch(self):
        B, T = self.B, self.T
        start = self.base + B * T * self.rank
        buf = self.tokens[start:start + B * T + 1]
        self.base += B * T * self.world
        if self.base + B * T * self.world + 1 > len(self.tokens):
            self.load_state(dict(shard=(self.shard + 1) % len(self.files), base=0))
        return buf[:-1].view(B, T), buf[1:].view(B, T)


def projection(step_secs, eval_secs, steps_left, evals_left, elapsed_h, setup_h, gpus, usd_per_gpu_hour=None):
    """Hours from renting to the end of training, and their cost in US dollars (None without a price)."""
    hours = setup_h + elapsed_h + (steps_left * step_secs + evals_left * eval_secs) / 3600
    return hours, None if usd_per_gpu_hour is None else hours * gpus * usd_per_gpu_hour


def machine_hours():
    """Hours since this machine's container started (Linux: PID 1's start time), or None elsewhere."""
    try:
        up = float(open("/proc/uptime").read().split()[0])
        start = int(open("/proc/1/stat").read().rsplit(")", 1)[1].split()[19]) / os.sysconf("SC_CLK_TCK")
        hours = (up - start) / 3600
    except (OSError, ValueError, IndexError):
        return None
    return hours if hours > 0 else None  # a container with its own /proc/uptime gives a negative age


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.add_argument
    a("--data-dir", default="edu_fineweb10B"); a("--log-dir", default="log")
    a("--micro-batch", type=int, default=64); a("--seq", type=int, default=1024); a("--total-batch", type=int, default=2**19)
    a("--max-steps", type=int, default=19073); a("--warmup-steps", type=int, default=715); a("--max-lr", type=float, default=6e-4)
    a("--n-layer", type=int, default=12); a("--n-head", type=int, default=12); a("--n-embd", type=int, default=768)
    a("--vocab", type=int, default=50304)  # 50,257 rounded up to a multiple of 128 (Section 2)
    a("--eval-every", type=int, default=250); a("--val-steps", type=int, default=20)
    a("--hellaswag", action=argparse.BooleanOptionalAction, default=True); a("--hellaswag-file", default="hellaswag/data/validation-00000-of-00001.parquet")
    a("--samples", action=argparse.BooleanOptionalAction, default=True)
    a("--ckpt-every", type=int, default=1000, help="full checkpoint; the previous one is deleted unless its step is a multiple of --keep-every")
    a("--keep-every", type=int, default=5000)
    a("--compile", action=argparse.BooleanOptionalAction, default=True)
    a("--resume"); a("--seed", type=int, default=1337); a("--device")
    a("--usd-per-gpu-hour", type=float); a("--usd-per-gbp", type=float, default=1.28); a("--budget-gbp", type=float, default=20.0)
    a("--setup-hours", type=float, help="machine time before this launch; default: the container's age (Linux), else 1")
    a("--finish-hours", type=float, default=1.0, help="machine time after training: copying back, destroying, coming back late")
    a("--guard-step", type=int, default=100)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    born = time.time()
    setup_h = args.setup_hours if args.setup_hours is not None else (machine_hours() or 1.0)
    if not args.resume and os.path.exists(os.path.join(args.log_dir, "log.txt")):  # every rank checks before any rank writes
        raise SystemExit(f"{args.log_dir}/log.txt exists: pass --resume to continue, or delete {args.log_dir} to start over")
    if args.device in (None, "cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available (check nvidia-smi); pass --device cpu to train on the CPU on purpose")
    ddp = "RANK" in os.environ
    cuda = torch.cuda.is_available() and args.device in (None, "cuda")
    if ddp:
        dist.init_process_group("nccl" if cuda else "gloo")
        rank, local, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
        device = f"cuda:{local}" if cuda else "cpu"
        if cuda:
            torch.cuda.set_device(device)
    else:
        rank, local, world = 0, 0, 1
        device = "cuda" if cuda else (args.device or "cpu")
    master = rank == 0
    dtype = torch.device(device).type
    B, T = args.micro_batch, args.seq
    assert args.total_batch % (B * T * world) == 0, "total batch must be a whole number of micro-batches per rank"
    accum = args.total_batch // (B * T * world)
    say = print if master else (lambda *a, **k: None)
    say(f"{world} rank(s) on {dtype}, {accum} micro-step(s) of {B} x {T} per rank, compile {args.compile}")
    if args.hellaswag:
        assert os.path.exists(args.hellaswag_file), f"{args.hellaswag_file} missing: run python hellaswag_eval.py --download"

    torch.manual_seed(args.seed)
    if cuda:
        torch.cuda.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")  # TF32 (Section 2)
    config = GPTConfig(block_size=T, vocab_size=args.vocab, n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, flash=True)
    raw = GPT(config).to(device)                  # the plain module: evaluation and checkpoints use it
    model = torch.compile(raw) if args.compile else raw
    if ddp:
        model = DDP(model, device_ids=[local] if cuda else None)
    opt = make_optimizer(raw)
    train = ShardLoader(args.data_dir, "train", B, T, rank, world)
    val = ShardLoader(args.data_dir, "val", B, T, rank, world)

    start, val_loss = 0, None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        for k in ("total_batch", "seq", "max_steps", "warmup_steps", "max_lr"):
            assert ck["args"][k] == vars(args)[k], f"--{k.replace('_', '-')} differs from the checkpoint's {ck['args'][k]}"
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        train.load_state(ck["loader"])
        cpu_rng, cuda_rng = ck["rng"][rank] if rank < len(ck["rng"]) else ck["rng"][0]
        torch.set_rng_state(cpu_rng)
        if cuda and cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng)
        start, val_loss = ck["step"], ck["val_loss"]
        say(f"resumed from {args.resume} at step {start}")
    os.makedirs(args.log_dir, exist_ok=True)
    log = open(os.path.join(args.log_dir, "log.txt"), "a" if args.resume else "w") if master else None

    def record(line):
        if master:
            log.write(line + "\n")
            log.flush()

    def summed(t):
        if ddp:
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return t

    def mean(t):  # average over ranks (Gloo has no AVG, so SUM and divide)
        return summed(t) / world

    @torch.no_grad()
    def validate():
        raw.eval()
        val.load_state(dict(shard=0, base=0))
        total = torch.zeros((), device=device)
        for _ in range(args.val_steps):
            x, y = (t.to(device) for t in val.next_batch())
            with torch.autocast(device_type=dtype, dtype=torch.bfloat16):
                total += raw(x, y)[1].detach() / args.val_steps
        return mean(total).item()

    previous = None  # (path, step) of the last checkpoint written

    def save(step):
        nonlocal previous
        own = (torch.get_rng_state(), torch.cuda.get_rng_state() if cuda else None)
        rngs = [own]
        if ddp:  # each rank's own generators: under torchrun every rank is a separate process
            rngs = [None] * world
            dist.all_gather_object(rngs, own)
        if not master:
            return
        path = os.path.join(args.log_dir, f"model_{step:05d}.pt")
        torch.save(dict(model=raw.state_dict(), config=raw.config, step=step, val_loss=val_loss, optimizer=opt.state_dict(),
                        rng=rngs, loader=train.state(), args=vars(args)), path + ".tmp")
        os.replace(path + ".tmp", path)  # a crash while saving leaves the last good file
        if previous and previous[1] % args.keep_every:
            os.remove(previous[0])
        previous = (path, step)

    step_times, eval_times = [], []
    for step in range(start, args.max_steps + 1):
        last = step == args.max_steps
        if step % args.eval_every == 0 or last:
            t0 = time.time()
            val_loss = validate()
            say(f"step {step:5d} | val {val_loss:.4f}")
            record(f"{step} val {val_loss:.6f}")
            if args.hellaswag:
                from hellaswag_eval import evaluate
                c, n = evaluate(raw, device, args.hellaswag_file, rank, world)
                c, n = summed(torch.tensor([c, n], device=device)).tolist()
                say(f"step {step:5d} | HellaSwag {c}/{n} = {c / n:.4f}")
                record(f"{step} hella {c / n:.4f}")
            if args.samples and (step > 0 or last):
                import tiktoken
                enc = tiktoken.get_encoding("gpt2")
                idx = torch.tensor(enc.encode("Hello, I'm a language model,"), device=device).repeat(4, 1)
                raw.eval()
                with torch.autocast(device_type=dtype, dtype=torch.bfloat16):
                    out = generate_topk(raw, idx, max_length=32, seed=42 + rank)
                # one write per rank, so the two ranks' lines do not cut into each other in a shared terminal or pipe
                print("\n".join(f"rank {rank} sample: {enc.decode(row)}" for row in out.tolist()), flush=True)
            if cuda:
                torch.cuda.synchronize()
            eval_times.append(time.time() - t0)
        if step > start and (step % args.ckpt_every == 0 or last):
            save(step)
        if last:
            break

        t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for micro in range(accum):
            x, y = (t.to(device) for t in train.next_batch())
            with model.no_sync() if ddp and micro < accum - 1 else nullcontext():  # average gradients once per update
                with torch.autocast(device_type=dtype, dtype=torch.bfloat16):
                    _, loss = model(x, y)
                loss = loss / accum
                loss_sum += loss.detach()
                loss.backward()
        loss_sum = mean(loss_sum)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)  # a NaN stops the run
        lr = get_lr(step, warmup=args.warmup_steps, peak=args.max_lr, floor=args.max_lr / 10, steps=args.max_steps)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        if cuda:
            torch.cuda.synchronize()
        dt = time.time() - t0
        step_times.append(dt)
        tps = args.total_batch / dt
        say(f"step {step:5d} | loss {loss_sum.item():.6f} | lr {lr:.4e} | norm {norm.item():.4f} | {dt * 1000:.0f} ms | "
            f"{tps:,.0f} tok/s ({tps / world:,.0f} per GPU)")
        record(f"{step} train {loss_sum.item():.6f}")

        done = step + 1 - start
        if done >= args.guard_step and (done - args.guard_step) % 1000 == 0:
            steady = step_times[10:] or step_times  # the first steps include compiling
            step_secs = sum(steady) / len(steady)
            evals_left = sum(1 for s in range(step + 1, args.max_steps + 1) if s % args.eval_every == 0 or s == args.max_steps)
            hours, usd = projection(step_secs, sum(eval_times) / max(1, len(eval_times)), args.max_steps - step - 1, evals_left,
                                    (time.time() - born) / 3600, setup_h + args.finish_hours, world, args.usd_per_gpu_hour)
            line = (f"COST GUARD at step {step}: {args.total_batch / step_secs:,.0f} tok/s ({args.total_batch / step_secs / world:,.0f} per GPU), "
                    f"{step_secs:.2f} s a step; about {hours:.1f} h from renting to destroying (incl. {setup_h:.1f} h before this launch "
                    f"and {args.finish_hours:g} h to finish), training ends about "
                    f"{time.strftime('%a %H:%M UTC', time.gmtime(born + (hours - setup_h - args.finish_hours) * 3600))}")
            if usd is not None:
                gbp = usd / args.usd_per_gbp
                line += (f"; on {world} GPU(s) at ${args.usd_per_gpu_hour:.2f}/GPU-h = ${usd:.2f} = £{gbp:.2f}; "
                         + (f"OVER the £{args.budget_gbp:g} budget" if gbp > args.budget_gbp
                            else f"within the £{args.budget_gbp:g} budget"))
            say(line)

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
