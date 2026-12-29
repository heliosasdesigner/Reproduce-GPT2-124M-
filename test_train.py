"""CPU checks for the paid run's code (train_gpt2.py, prep_fineweb.py, hellaswag_eval.py). Run with python test_train.py.

The main check: 20 straight steps give the same losses as 10 steps, a resume, and 10 more, on one process and on
two Gloo processes (torchrun). Two planted defects must break it: a resume without the optimizer state, and a resume
without the loader position."""
import io
import os
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import train_gpt2 as tg
from gpt2_model import GPT, GPTConfig
from section3 import optimizer as make_optimizer

HERE = Path(__file__).resolve().parent
TINY = ["--n-layer", "2", "--n-head", "2", "--n-embd", "32", "--vocab", "64", "--seq", "16", "--micro-batch", "2",
        "--total-batch", "64", "--max-steps", "20", "--warmup-steps", "2", "--max-lr", "1e-2", "--eval-every", "5",
        "--val-steps", "2", "--ckpt-every", "10", "--keep-every", "10", "--no-compile", "--no-hellaswag", "--no-samples",
        "--device", "cpu", "--guard-step", "5", "--usd-per-gpu-hour", "0.80", "--setup-hours", "1"]


def shards(root):
    rng = np.random.default_rng(0)
    os.makedirs(root)
    np.save(f"{root}/edufineweb_val_000000.npy", rng.integers(0, 64, 200).astype(np.uint16))
    for i in (1, 2, 3):  # 300 tokens: a shard lasts 4 updates of 64 tokens, so 20 steps cross every boundary
        np.save(f"{root}/edufineweb_train_{i:06d}.npy", rng.integers(0, 64, 300).astype(np.uint16))


def run(data, log, *extra, ranks=1):
    if ranks == 1:
        cmd = [sys.executable, "train_gpt2.py"]
    else:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=1", f"--nproc_per_node={ranks}",
               "--master_addr=127.0.0.1", f"--master_port={port}", "train_gpt2.py"]
    out = subprocess.run(cmd + TINY + ["--data-dir", data, "--log-dir", log, *extra], cwd=HERE, capture_output=True, text=True,
                         env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-3000:]
    return out.stdout


def losses(log):
    rows = [line.split() for line in open(f"{log}/log.txt")]
    return {(int(s), kind): v for s, kind, v in rows}


def resume_matches(d, ranks, plant=None):
    """True when steps 10-19 after a resume equal steps 10-19 of the straight run (each value to 6 decimals)."""
    straight, resumed = f"{d}/straight{ranks}", f"{d}/resumed{ranks}{plant or ''}"
    if not os.path.exists(straight):
        run(f"{d}/data", straight, ranks=ranks)
    ck_path = f"{straight}/model_00010.pt"
    if plant:
        ck = torch.load(ck_path, weights_only=False)
        if plant == "optimizer":  # what a checkpoint without AdamW's m and v gives
            ck["optimizer"] = make_optimizer(GPT(ck["config"])).state_dict()
        if plant == "loader":     # what a checkpoint without the shard and position gives
            ck["loader"] = dict(shard=0, base=0)
        ck_path = f"{d}/planted-{plant}{ranks}.pt"
        torch.save(ck, ck_path)
    out = run(f"{d}/data", resumed, "--resume", ck_path, ranks=ranks)
    assert "resumed from" in out
    a, b = losses(straight), losses(resumed)
    later = sorted(k for k in a if k[0] >= 10)
    assert later == sorted(b) and len(later) == 10 + 3, later  # 10 train lines, val at 10, 15 and 20
    return all(a[k] == b[k] for k in later), max(abs(float(a[k]) - float(b[k])) for k in later)


def check_resume():
    with tempfile.TemporaryDirectory() as d:
        shards(f"{d}/data")
        for ranks in (1, 2):
            same, gap = resume_matches(d, ranks)
            assert same, f"{ranks} rank(s): resumed losses differ from the straight run by up to {gap}"
            print(f"ok: {ranks} rank(s), 20 straight steps = 10 + resume + 10 (13 values identical to 6 decimals)")
            for plant in ("optimizer", "loader"):
                same, gap = resume_matches(d, ranks, plant)
                assert not same, f"planted defect not caught: resume without the {plant} state"
                print(f"ok: planted defect caught, {ranks} rank(s): resume without the {plant} state differs by up to {gap:.6f}")
        saved = sorted(p.name for p in Path(f"{d}/straight1").glob("model_*.pt"))
        assert saved == ["model_00010.pt", "model_00020.pt"], saved
        ck = torch.load(f"{d}/straight1/model_00010.pt", weights_only=False)
        assert set(ck) == {"model", "config", "step", "val_loss", "optimizer", "rng", "loader", "args"}
        assert ck["step"] == 10 and len(ck["optimizer"]["state"]) > 0 and ck["loader"]["shard"] in (0, 1, 2)
        ck2 = torch.load(f"{d}/straight2/model_00010.pt", weights_only=False)
        assert len(ck2["rng"]) == 2  # one (CPU, CUDA) entry per rank


def check_pruning():
    """Rolling checkpoints: a file whose step is not a multiple of --keep-every is deleted when the next one is saved."""
    with tempfile.TemporaryDirectory() as d:
        shards(f"{d}/data")
        run(f"{d}/data", f"{d}/log", "--ckpt-every", "5", "--keep-every", "10")
        saved = sorted(p.name for p in Path(f"{d}/log").glob("model_*.pt"))
        assert saved == ["model_00010.pt", "model_00020.pt"], saved  # 5 and 15 were rolled over
        print("ok: rolling checkpoints keep steps 10 and 20, delete 5 and 15")


def check_refusals():
    with tempfile.TemporaryDirectory() as d:
        shards(f"{d}/data")
        np.save(f"{d}/data/edufineweb_train_000004.npy", np.arange(64, dtype=np.uint16))  # one window exactly: too short
        loader = tg.ShardLoader(f"{d}/data", "train", 2, 16, world=2)
        assert [Path(f).name[-10:-4] for f in loader.files] == ["000001", "000002", "000003"], loader.files
        for _ in range(40):  # 10 passes over the shards
            loader.next_batch()
        run(f"{d}/data", f"{d}/log", "--max-steps", "5")
        for extra, message in ((["--max-steps", "5"], "log.txt exists: pass --resume"),
                               (["--max-steps", "5", "--log-dir", f"{d}/log2", "--device", "cuda"], "CUDA is not available")):
            out = subprocess.run([sys.executable, "train_gpt2.py", *TINY, "--data-dir", f"{d}/data", "--log-dir", f"{d}/log", *extra],
                                 cwd=HERE, capture_output=True, text=True)
            assert out.returncode != 0 and message in out.stderr, out.stderr[-1500:]
    print("ok: refuses a fresh start over an existing log.txt and a run without CUDA; skips a train shard shorter than one window")


def check_export():
    import export_hf
    from safetensors.torch import load_model
    with tempfile.TemporaryDirectory() as d:
        shards(f"{d}/data")
        run(f"{d}/data", f"{d}/log", "--keep-every", "20")
        export_hf.main([f"{d}/log/model_00020.pt", "--out", f"{d}/hf", "--hellaswag", "0.3012", "--repo", "someone/gpt2-test"])
        ck = torch.load(f"{d}/log/model_00020.pt", map_location="cpu", weights_only=False)
        trained = GPT(ck["config"]); trained.load_state_dict(ck["model"])
        back = GPT(GPTConfig(**__import__("json").load(open(f"{d}/hf/config.json"))))
        load_model(back, f"{d}/hf/model.safetensors")
        x = torch.randint(0, 64, (2, 16))
        assert torch.equal(trained(x)[0], back(x)[0]), "exported weights differ"
        size, full = os.path.getsize(f"{d}/hf/model.safetensors"), os.path.getsize(f"{d}/log/model_00020.pt")
        assert size < full / 2, (size, full)  # weights only: no AdamW state
        readme = open(f"{d}/hf/README.md").read()
        for want in ("ODC-By) v1.0", "CommonCrawl's Terms of Use", "l8pRSuU81PU", f"| {ck['val_loss']:.4f} |", "0.3012",
                     "20 steps of 64", "on 1 GPU(s)", "2 layers, 2 heads, 32 wide, vocabulary 64", 'repo = "someone/gpt2-test"',
                     "holds the\nvalidation loss every 5 steps"):
            assert want in readme, want
        assert open(f"{d}/hf/log.txt").read() == open(f"{d}/log/log.txt").read()
        export_hf.main([f"{d}/log/model_00020.pt", "--out", f"{d}/hf2"])
        assert "| not measured |" in open(f"{d}/hf2/README.md").read()  # TINY runs without HellaSwag
    print(f"ok: export: same outputs from model.safetensors + config.json, {size / full:.0%} of the checkpoint; model card filled in")


def check_guard():
    # Worked by hand: 1.5 s a step is 524,288 / 1.5 = 349,525 tok/s, 174,763 per GPU. 19,073 steps take 7.947 h,
    # 77 evaluations of 30 s take 0.642 h, plus 1 h setup: 9.589 h on 2 GPUs at $0.80 = $15.34 = £11.99 at $1.28.
    hours, usd = tg.projection(1.5, 30, 19073, 77, 0.0, 1.0, 2, 0.80)
    assert abs(hours - 9.589) < 1e-3 and abs(usd - 15.34) < 1e-2 and abs(usd / 1.28 - 11.99) < 1e-2, (hours, usd)
    assert tg.projection(1.5, 30, 19073, 77, 0.0, 1.0, 2)[1] is None
    for uptime, start_ticks, want in (("7300.0 1", 10000, 2.0), ("100.0 1", 36000, None)):  # container age; own /proc/uptime
        proc = {"/proc/uptime": uptime, "/proc/1/stat": f"1 (odd (name)) S {'0 ' * 18}{start_ticks} 0"}
        tg.open = lambda path, *a, **k: io.StringIO(proc[path])
        try:
            with mock.patch("os.sysconf", return_value=100):
                got = tg.machine_hours()
        finally:
            del tg.open
        assert got == want, (uptime, got)
    with tempfile.TemporaryDirectory() as d:
        shards(f"{d}/data")
        out = run(f"{d}/data", f"{d}/log", "--budget-gbp", "0")
        lines = [l for l in out.splitlines() if l.startswith("COST GUARD")]
        assert [int(re.search(r"step (\d+)", l).group(1)) for l in lines] == [4], lines  # after 5 steps, then every 1,000
        assert "OVER the £0 budget" in lines[0] and "at $0.80/GPU-h" in lines[0] and "(incl. 1.0 h before this launch and 1 h to finish), training ends about " in lines[0], lines[0]
        assert "within" in [l for l in run(f"{d}/data", f"{d}/log2").splitlines() if l.startswith("COST GUARD")][0]
    print("ok: cost guard: worked example 9.59 h, $15.34, £11.99; prints at step 5, flags a run over budget")


def check_compile_shares_weights():
    raw = GPT(GPTConfig(block_size=16, vocab_size=64, n_layer=1, n_head=2, n_embd=32, flash=True))
    compiled = torch.compile(raw)
    assert all(a is b for a, b in zip(raw.parameters(), compiled.parameters()))
    assert not any(k.startswith("_orig_mod.") for k in raw.state_dict()) and all(k.startswith("_orig_mod.") for k in compiled.state_dict())
    x = torch.randint(0, 64, (2, 16))
    slow = GPT(GPTConfig(block_size=16, vocab_size=64, n_layer=1, n_head=2, n_embd=32))
    slow.load_state_dict(raw.state_dict())
    assert torch.allclose(raw(x)[0], slow(x)[0], atol=1e-5)  # flash attention = the Section 1 attention
    print("ok: compile wraps the same parameters, checkpoints from the plain module carry no _orig_mod. prefix; flash = Section 1 attention")


def check_prep():
    import multiprocessing as mp
    import pyarrow as pa
    import pyarrow.parquet as pq
    import tiktoken
    import prep_fineweb as pf
    enc = tiktoken.get_encoding("gpt2")
    texts = ["Hello world.", "A second document, a little longer than the first.", "Third."]
    with tempfile.TemporaryDirectory() as d:
        pq.write_table(pa.table({"text": texts, "id": ["a", "b", "c"]}), f"{d}/part.parquet")
        writer = pf.ShardWriter(f"{d}/out", size=8)
        with mp.Pool(2) as pool:
            pf.process(f"{d}/part.parquet", writer, pool, batch=2)
        writer.flush()
        files = sorted(os.listdir(f"{d}/out"), key=lambda f: f[-10:])  # by shard number
        want = np.concatenate([[enc.eot_token] + enc.encode_ordinary(t) for t in texts]).astype(np.uint16)
        got = np.concatenate([np.load(f"{d}/out/{f}") for f in files])
        assert files[0] == "edufineweb_val_000000.npy" and all("_train_" in f for f in files[1:]), files
        assert np.array_equal(got, want) and all(len(np.load(f"{d}/out/{f}")) == 8 for f in files[:-1])
    print(f"ok: prep writes {len(files)} shards of 8 tokens, val first, documents in order, each led by <|endoftext|>")


def check_hellaswag():
    import tiktoken
    import pyarrow as pa
    import pyarrow.parquet as pq
    import hellaswag_eval as he
    enc = tiktoken.get_encoding("gpt2")
    ex = dict(ctx="A man is sitting on a roof. he", endings=["is up.", "falls down the stairs today.", "sings.", "waves."], label=1)
    tokens, mask, label = he.render(enc, ex)
    ctx = enc.encode(ex["ctx"])
    assert tokens.shape == (4, len(ctx) + len(enc.encode(" falls down the stairs today.")))
    for i, e in enumerate(ex["endings"]):
        e = enc.encode(" " + e)
        assert tokens[i, :len(ctx)].tolist() == ctx and tokens[i, len(ctx):len(ctx) + len(e)].tolist() == e
        assert mask[i].nonzero().flatten().tolist() == list(range(len(ctx), len(ctx) + len(e)))

    class Pick(torch.nn.Module):  # logits that make one chosen row's ending tokens certain
        def __init__(self, row):
            super().__init__()
            self.row = row

        def forward(self, idx):
            logits = torch.zeros(*idx.shape, 50304)
            logits[self.row, :-1].scatter_(1, idx[self.row, 1:, None], 50.)
            return logits, None
    with tempfile.TemporaryDirectory() as d:
        pq.write_table(pa.table({"ctx": [ex["ctx"]] * 2, "endings": [ex["endings"]] * 2, "label": ["1", "1"]}), f"{d}/v.parquet")
        assert he.evaluate(Pick(1), "cpu", f"{d}/v.parquet") == (2, 2)
        assert he.evaluate(Pick(2), "cpu", f"{d}/v.parquet") == (0, 2)
        assert he.evaluate(Pick(1), "cpu", f"{d}/v.parquet", rank=1, world=2) == (1, 1)
    print("ok: HellaSwag rows and masks, the lowest-loss ending wins, questions split by rank")


def check_real_vocab():
    """The real vocabulary (50,304) and real text on two Gloo ranks for 2 steps, with HellaSwag on a 4-question stand-in
    file and samples on: the paths the tiny runs switch off. Two small layers keep it quick (bf16 on this CPU is slow)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(1)
        os.makedirs(f"{d}/data")
        for name in ("val_000000", "train_000001"):
            np.save(f"{d}/data/edufineweb_{name}.npy", rng.integers(0, 50257, 5000).astype(np.uint16))
        ends = ["is up.", "falls down.", "sings.", "waves."]
        pq.write_table(pa.table({"ctx": ["A man is sitting on a roof. he"] * 4, "endings": [ends] * 4, "label": ["0", "1", "2", "3"]}), f"{d}/h.parquet")
        args = ["--data-dir", f"{d}/data", "--log-dir", f"{d}/log", "--n-layer", "2", "--n-embd", "64", "--n-head", "2",
                "--micro-batch", "1", "--seq", "64", "--total-batch", "128",
                "--max-steps", "2", "--warmup-steps", "1", "--eval-every", "1000", "--val-steps", "1", "--no-compile", "--device", "cpu",
                "--hellaswag-file", f"{d}/h.parquet", "--guard-step", "1", "--usd-per-gpu-hour", "0.80"]
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        out = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nnodes=1", "--nproc_per_node=2", "--master_addr=127.0.0.1",
                              f"--master_port={port}", "train_gpt2.py", *args], cwd=HERE, capture_output=True, text=True)
        assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-3000:]
        o = out.stdout
        assert "2 rank(s) on cpu, 1 micro-step(s) of 1 x 64 per rank" in o, o[:300]
        assert re.search(r"step     0 \| HellaSwag [0-4]/4 = ", o) and re.search(r"step     2 \| HellaSwag [0-4]/4 = ", o), o
        for r in (0, 1):
            assert o.count(f"rank {r} sample: Hello, I'm a language model,") == 4
        assert "COST GUARD at step 0:" in o and sorted(p.name for p in Path(f"{d}/log").glob("model_*.pt")) == ["model_00002.pt"]
        ck = torch.load(f"{d}/log/model_00002.pt", weights_only=False)
        assert ck["model"]["lm_head.weight"].shape == (50304, 64) and ck["step"] == 2
    print("ok: real vocabulary on 2 Gloo ranks: HellaSwag 4 questions counted across ranks, 4 samples per rank, guard, final checkpoint")


if __name__ == "__main__":
    print("torch", torch.__version__)
    check_refusals()
    check_export()
    check_guard()
    check_compile_shares_weights()
    check_prep()
    check_hellaswag()
    check_pruning()
    check_resume()
    check_real_vocab()
    print("all train checks passed")
