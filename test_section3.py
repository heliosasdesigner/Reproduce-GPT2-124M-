"""Section 3 CPU checks, including two local Gloo processes. Run with python test_section3.py."""
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

import section3 as s
from ddp_demo import local_batches
from gpt2_model import GPT, GPTConfig, DataLoaderLite


def check_math():
    for step, expected in [(0, 6e-4 / 715), (714, 6e-4), (715, 6e-4), (9894, 3.3e-4), (19073, 6e-5), (20000, 6e-5)]:
        assert math.isclose(s.get_lr(step), expected), step
    for schedule, middle in [("constant", 6e-4), ("linear", .00033), ("cosine", .00033), ("exponential", math.sqrt(6e-4 * 6e-5))]:
        assert math.isclose(s.get_lr(0, schedule, warmup=0), 6e-4)
        assert math.isclose(s.get_lr(9894, schedule), middle)
        assert math.isclose(s.get_lr(19074, schedule), 6e-4 if schedule == "constant" else 6e-5)
    assert s.get_lr(5305, "cosine") > s.get_lr(5305, "linear")
    assert s.get_lr(14483, "cosine") < s.get_lr(14483, "linear")
    for bad in [dict(schedule="unknown"), dict(warmup=s.STEPS), dict(floor=0)]:
        try:
            s.get_lr(0, **bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert [s.accum_steps(b, 1024, w) for b, w in [(16, 1), (16, 8), (64, 8)]] == [32, 4, 1]
    for bad in [(3, 1024, 1), (0, 1024, 1), (128, 1024, 8)]:
        try:
            s.accum_steps(*bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    for pair, length, result in [((3, 4), 5, (.6, .8)), ((.3, .4), .5, (.3, .4)), ((0, 0), 0, (0, 0))]:
        old, clipped = s.clip_pair(*pair)
        assert math.isclose(old, length) and all(abs(x - y) < 1e-6 for x, y in zip(clipped, result))
    row = s.adam_steps([1., -2.])[-1]
    assert math.isclose(row["m"], -.11) and math.isclose(row["v"], .2475)
    with torch.device("meta"):
        groups = s.groups(GPT(GPTConfig(vocab_size=50304)))
    assert [(len(g["params"]), g["weight_decay"]) for g in groups] == [(50, 0.1), (98, 0.)]
    assert sum(p.numel() for p in groups[1]["params"]) == 121344
    assert len({id(p) for g in groups for p in g["params"]}) == 148
    assert s.rank_window(1, 2, 2, 4, 1) == (24, 32)
    # The first prediction is context, the last row includes padding. Only the shifted suffix counts.
    tokens = torch.tensor([[0, 0, 1, 0], [0, 0, 1, 1]])
    mask = torch.tensor([[0, 0, 1, 0], [0, 0, 1, 1]])
    logits = torch.tensor([[[0., 50.], [0., math.log(3)], [0., 0.], [50., 0.]]]).repeat(2, 1, 1)
    expected = torch.tensor([math.log(4/3), (math.log(4/3) + math.log(2))/2])
    assert torch.allclose(s.ending_losses(logits, tokens, mask), expected)
    assert not torch.allclose(s.ending_losses(logits, tokens, torch.ones_like(mask)), expected)
    try:
        s.ending_losses(logits, tokens, torch.zeros_like(mask))
    except ValueError:
        pass
    else:
        raise AssertionError("empty ending accepted")


def check_mse_comparison():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1337)
        full, unscaled, scaled = s.mse_comparison()
        # Differentiate mean squared error directly, without relying on autograd.
        torch.random.default_generator.manual_seed(1337)
        w = torch.nn.Linear(16, 1, bias=False, dtype=torch.float64).weight.detach()
        x = torch.randn(4, 16, dtype=torch.float64)
        y = torch.randn(4, 1, dtype=torch.float64)
    residual = x @ w.T - y
    expected_loss = residual.square().sum().item() / 4
    expected_grad = residual.T @ x / 2
    assert expected_loss > 0 and expected_grad.norm() > 0
    for (loss, grad), scale in [(full, 1), (unscaled, 4), (scaled, 1)]:
        assert math.isclose(loss, scale * expected_loss, rel_tol=1e-12)
        torch.testing.assert_close(grad, scale * expected_grad, rtol=1e-12, atol=1e-12)
    print("16 MSE gradients match the analytic mean. Without division the loss and gradients are 4x.")


def check_accumulation_example():
    runs = s.accumulation_example()["runs"]
    rows = runs["split"]
    assert [r["grad"] for r in rows[:5]] == [None, .5, 0., 1.5, 1.25]
    assert all(r["steps"] == 0 and r["w"] == 1. and r["m"] is None and r["v"] is None for r in rows[:6])
    assert rows[-4]["grad"] == runs["full"][-4]["grad"]
    assert runs["sum"][-4]["grad"] == 5. and runs["clear"][-4]["grad"] == -.25
    assert runs["clear"][-2]["w"] > 1
    assert rows[-3:] == runs["full"][-3:]
    g = 1.25 / (1.25 + 1e-6)
    assert math.isclose(rows[-3]["grad"], g)
    assert math.isclose(rows[-2]["m"], .1 * g) and math.isclose(rows[-2]["v"], .05 * g**2)
    assert math.isclose(rows[-2]["w"], 1 - 6e-4 * (.1 + g / (g + 1e-8)))
    assert rows[-1]["grad"] is None and rows[-1]["steps"] == 1
    for key in ("w", "m", "v"):
        assert rows[-1][key] == rows[-2][key]
    print("Four backward calls match one batch. Missing division and early clearing detected.")


def check_launcher():
    # Reassemble actual batches in round/worker order. Repeated token IDs can hide an offset bug.
    for size in (1, 2, 8):
        workers = [local_batches(rank, size, "cpu") for rank in range(size)]
        pairs = [pair for turn in zip(*workers) for pair in turn]
        assert [x.storage_offset() for x, _ in pairs] == list(range(0, 256, 8))
        assert [y.storage_offset() for _, y in pairs] == list(range(1, 257, 8))
        assert all(x.shape == y.shape == (1, 8) for x, y in pairs)
        x, y = (torch.cat(group, dim=1).flatten() for group in zip(*pairs))
        assert torch.equal(x[1:], y[:-1])
        if size == 1:
            reference = (x, y)
        else:
            torch.testing.assert_close((x, y), reference)
    # The same rank 0 occurs with and without a process group.
    demo = Path(__file__).with_name("ddp_demo.py")
    env = {key: value for key, value in os.environ.items() if key not in
           {"RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"}}
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    for world in [0, 1, 2]:
        args = [sys.executable]
        if world:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            args += ["-m", "torch.distributed.run", "--master-addr=127.0.0.1", f"--master-port={port}",
                     f"--nproc-per-node={world}"]
        output = subprocess.check_output([*args, str(demo)], env=env, text=True, timeout=90)
        size = world or 1
        for rank in range(size):
            line = (f"DDP={bool(world)} rank={rank} local_rank={rank} world_size={size} "
                    f"device=cpu first_offset={8 * rank} passes={32 // size}")
            assert output.splitlines().count(line) == 1, output
        assert output.count("Update 1 |") == 1, output
        stats = [float(x) for x in re.findall(r"(?:loss|norm)=([0-9.]+)", output)]
        assert len(stats) == 2 and min(stats) > 0
        if not world:
            baseline = stats
        else:
            torch.testing.assert_close(stats, baseline, atol=1e-6, rtol=1e-5)
    print("Python, torchrun with one worker, and two Gloo workers agree on loss and pre-clip norm.")


def check_loader():
    # The rank-aware DataLoaderLite (2:57:32) reads rank_window's slices; 8 * 7 spare tokens keep rank 7 from resetting early.
    tokens = torch.arange(257 + 8 * 7)
    for world in (1, 2, 8):
        for rank in range(world):
            loader = DataLoaderLite(tokens, 1, 8, rank, world)
            for micro in range(32 // world):
                x, y = loader.next_batch()
                start, stop = s.rank_window(rank, world, 1, 8, micro)
                assert x.flatten().tolist() == list(range(start, stop)) and y[0, -1].item() == stop
    # Each rank checks its own position: with 33 tokens rank 0 continues at 16 while rank 1 returns to 8.
    for n, starts in [(25, [0, 8]), (33, [16, 8]), (41, [16, 24])]:
        second = []
        for rank in range(2):
            loader = DataLoaderLite(torch.arange(n), 1, 8, rank, 2)
            loader.next_batch()
            second.append(loader.next_batch()[0][0, 0].item())
        assert second == starts, (n, second)


def check_ddp_rules(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    try:
        # The sync flag: set before forward (build-nanogpt after the video) matches one big batch;
        # set before backward (the video), forward reads the previous value, so the ranks drift apart.
        for before_forward in (True, False):
            reference, batches, _ = s.example()
            model = DDP(s.example()[0])
            x, y = (torch.cat(z) for z in zip(*batches))
            reference(x, y)[1].backward()
            s.lecture_backward(model, batches[rank::world], before_forward)
            error = max((p.grad - q.grad).abs().max().item() for p, q in zip(model.parameters(), reference.parameters()))
            if before_forward:
                assert error < 2e-6, f"flag before forward: gradient error {error:.2e}"
            else:
                assert error > 1e-3, f"flag before backward now matches ({error:.2e}): the warning is out of date"
        # Which micro-batches get averaged. With K = 2, "first averaged" and "all but the last averaged" agree,
        # so use K = 3 with different data per rank and step, and rebuild each rank's .grad from local gradients.
        K = 3
        ids = torch.randint(1, 8, (world * K, 9), generator=torch.Generator().manual_seed(0))
        data = [[(ids[r * K + i, None, :-1], ids[r * K + i, None, 1:]) for i in range(K)] for r in range(world)]
        plain = s.example()[0]
        local = []  # local[r][i]: gradients of rank r's micro-batch i, loss divided by K, no communication
        for r in range(world):
            local.append([])
            for x, y in data[r]:
                plain.zero_grad(set_to_none=True)
                (plain(x, y)[1] / K).backward()
                local[r].append([p.grad.clone() for p in plain.parameters()])
        def predicted(averaged):
            # .grad on this rank when the micro-batches in `averaged` are all-reduced and the rest stay local.
            return [sum(sum(local[r][i][j] for r in range(world)) / world if i in averaged else local[rank][i][j]
                        for i in range(K)) for j in range(len(local[rank][0]))]
        def gap(a, b):
            return max((u - v).abs().max().item() for u, v in zip(a, b))
        assert gap(predicted({0}), predicted(set(range(K - 1)))) > 1e-3, "K = 3 cannot tell first from all-but-last"
        for before_forward, averaged in ((True, set(range(K))), (False, {0})):  # the video's placement: first only
            model = DDP(s.example()[0])
            s.lecture_backward(model, data[rank], before_forward)
            error = gap([p.grad for p in model.parameters()], predicted(averaged))
            assert error < 2e-6, f"flag before {'forward' if before_forward else 'backward'}, K = {K}: " \
                                 f"averaged {sorted(averaged)} is off by {error:.2e}"
        # train_step all-reduces gradients once per update, however many micro-batches it runs.
        def counted(model):
            calls = []
            def hook(state, bucket):
                calls.append(1)
                return dist.all_reduce(bucket.buffer().div_(world), async_op=True).get_future().then(lambda f: f.value()[0])
            model.register_comm_hook(None, hook)
            return calls
        _, batches, _ = s.example()
        model = DDP(s.example()[0])
        step_calls = counted(model)
        s.train_step(model, s.optimizer(model), batches[rank::world], 0)
        one = DDP(s.example()[0])
        one_calls = counted(one)
        one(*batches[rank])[1].backward()
        assert len(batches[rank::world]) > 1 and len(step_calls) == len(one_calls) > 0, (len(step_calls), len(one_calls))
    finally:
        dist.destroy_process_group()


def check_cleanup(rank, world, port):
    # ddp_demo.main() must close its process group on every rank.
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    import ddp_demo
    ddp_demo.main()
    assert not dist.is_initialized(), f"rank {rank} left its process group open"


def compare_step(rank, world, rendezvous):
    if world > 1:
        torch.set_num_threads(1)
        dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    try:
        reference, batches, val = s.example()
        model, _, _ = s.example()
        assert len(batches) == 4 and len(val) == 2
        if world > 1:
            model = DDP(model)
        optimizer = s.optimizer(model)
        assert optimizer.param_groups[0]["betas"] == (.9, .95) and optimizer.param_groups[0]["eps"] == 1e-8
        ref_opt = s.optimizer(reference)
        x, y = (torch.cat(z) for z in zip(*batches))
        # Independent route through one large batch, no micro-batch loop.
        loss = reference(x, y)[1]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.)
        for group in ref_opt.param_groups:
            group["lr"] = 6e-4
        ref_opt.step()
        got = s.train_step(model, optimizer, batches[rank::world], 714)
        assert math.isclose(got["loss"], loss.item(), abs_tol=1e-6)
        assert math.isclose(got["norm"], norm.item(), abs_tol=1e-5)
        for p, q in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(p, q, atol=2e-6, rtol=1e-5)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_math()
    check_launcher()
    check_mse_comparison()
    check_accumulation_example()
    demo = s.run_example()
    assert len(demo["rows"]) == 8 and demo["rows"][0]["norm"] > 1
    assert demo["after"] < demo["rows"][0]["validation"] and min(range(4), key=demo["scores"].__getitem__) == 3
    compare_step(0, 1, None)
    print("AdamW, clipping, schedule, groups, accumulation, split and masked scoring passed")
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(compare_step, args=(2, (Path(d) / "store").as_uri()), nprocs=2)
    print("Two Gloo ranks match one large CPU batch on loss, pre-clip norm, gradients and updated weights")
    check_loader()
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(check_ddp_rules, args=(2, (Path(d) / "store").as_uri()), nprocs=2)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(check_cleanup, args=(2, port), nprocs=2)
    print("Rank-aware loader resets per rank; sync flag before forward matches one batch, before backward averages only the first of K = 3; "
          "one gradient all-reduce per update; every rank closes its group")
