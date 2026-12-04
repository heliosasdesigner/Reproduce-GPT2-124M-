# One line per training step: loss, dt and tokens/s, checked as they arrive and appended to a JSON-lines file.
# Karpathy prints step, loss, dt and tok/sec from Section 2 on; this adds the checks and keeps the record.
#   log = StepLog("run.jsonl", tokens_per_step=B * T, device=device)
#   for step in range(max_steps):
#       log.start()
#       ... zero_grad, forward, backward, step ...
#       log.end(step, loss)        # waits for the GPU, then times, checks, prints and writes
import json, math, statistics, time

import torch


def sync(device):  # "cuda", "cuda:1", "mps" or a torch.device
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


class StepLog:
    # init: a fresh model guesses every token about equally, so step 0's loss should be near ln(vocab) (10.82 for 50,257)
    # slow: a step more than SLOW times the median of the steps so far (after warm-up) means something else took the machine
    SLOW, INIT_TOL = 2.0, 1.0

    def __init__(self, path, tokens_per_step, device, vocab_size=50257, warmup=1):
        self.path, self.tokens, self.device, self.warmup = path, tokens_per_step, device, warmup
        self.ln_v, self.dts, self.t0, self.calls = math.log(vocab_size), [], None, 0
        open(path, "w").close()

    def start(self):
        sync(self.device)  # do not charge the previous step's queued GPU work to this one
        self.t0 = time.perf_counter()

    def end(self, step, loss, **extra):
        loss = loss.item() if torch.is_tensor(loss) else float(loss)  # .item() also waits for the GPU
        sync(self.device)
        dt = max(time.perf_counter() - self.t0, 1e-9)
        extra = {k: v.item() if torch.is_tensor(v) else v for k, v in extra.items()}  # e.g. norm=norm
        row = {"step": step, "loss": loss if math.isfinite(loss) else None, "dt_ms": round(1000 * dt, 2), "tok_s": round(self.tokens / dt), **extra, "flags": []}
        if not math.isfinite(loss):
            row["flags"].append("nonfinite")  # written as null: strict JSON has no NaN
        elif step == 0 and abs(loss - self.ln_v) > self.INIT_TOL:
            row["flags"].append("init")
        self.calls += 1
        if self.calls <= self.warmup:  # counted per run, so a resumed run (step 5000 on) is warmed up too
            row["flags"].append("warmup")  # first steps include one-off costs: allocation, kernel loading, compiling
        else:
            if len(self.dts) >= 3 and dt > self.SLOW * statistics.median(self.dts):
                row["flags"].append("slow")
            self.dts.append(dt)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"step {step:4d} | loss {loss:.4f} | dt {row['dt_ms']:8.2f} ms | tok/s {row['tok_s']:,}"
              + "".join(f" | {k} {v:.4g}" for k, v in extra.items()) + (f" | {' '.join(row['flags'])}" if row["flags"] else ""))
        if "nonfinite" in row["flags"]:
            raise FloatingPointError(f"loss is {loss} at step {step}: stop and look before spending more compute")
        return row


if __name__ == "__main__":  # self-check: each flag fires on its defect and stays silent on a normal run
    import os, tempfile

    calls = []  # 1. honest timing: every spelling of a GPU device synchronises it
    real = torch.cuda.synchronize, torch.mps.synchronize
    torch.cuda.synchronize, torch.mps.synchronize = (lambda: calls.append("cuda")), (lambda: calls.append("mps"))
    try:
        for d in ("cuda", "cuda:1", torch.device("cuda", 0), "mps", "mps:0", torch.device("mps"), "cpu"):
            sync(d)
    finally:
        torch.cuda.synchronize, torch.mps.synchronize = real
    assert calls == ["cuda"] * 3 + ["mps"] * 3, calls

    p = os.path.join(tempfile.mkdtemp(), "check.jsonl")  # 2. the flags: each fires on its defect and stays silent on a normal run
    log = StepLog(p, tokens_per_step=1000, device="cpu")
    flags = []
    for s, (loss, nap) in enumerate([(10.9, 0), (9.0, .05), (8.5, .05), (8.0, .05), (7.6, .05), (7.4, .05), (7.3, .5)]):
        log.start(); time.sleep(nap); flags.append(log.end(s, loss, lr=torch.tensor(3e-4))["flags"])
    assert flags[:6] == [["warmup"], [], [], [], [], []], flags  # a normal start: no alarms
    assert flags[6] == ["slow"], flags                           # a planted 10x delay
    resumed = StepLog(p, 1000, "cpu"); resumed.start()
    assert resumed.end(5000, 3.1)["flags"] == ["warmup"]         # a resumed run's first step is warm-up too, and not an init error
    bad = StepLog(p, 1000, "cpu"); bad.start()
    assert bad.end(0, 3.0)["flags"] == ["init", "warmup"]         # a planted wrong starting loss
    for x in (float("nan"), float("inf")):
        try:
            bad.start(); bad.end(1, x); raise AssertionError(f"{x} did not stop the run")
        except FloatingPointError:
            pass
    rows = [json.loads(l) for l in open(p)]  # strict JSON: the stopped steps are written, their loss as null
    assert len(rows) == 3 and rows[1]["loss"] is None and rows[1]["flags"] == ["nonfinite"], rows
    print("steplog self-check passed")
