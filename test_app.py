"""One runnable check: the model has GPT-2's 124,439,808 parameters, two sessions can import transformers at once, every tab renders without an exception before and
after loading OpenAI's weights, our logits match Hugging Face's, and a short training run and sampling work.
Run:  python test_app.py   (needs internet the first time, for the weights and tiny Shakespeare)
"""
import json
import math
import pathlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

from streamlit.testing.v1 import AppTest

from gpt2_model import GPT, GPTConfig, n_params

assert n_params(GPT(GPTConfig())) == 124_439_808

# Two browser sessions = two threads. If the second starts transformers' first import while the first is still inside
# it, the plain import fails with "cannot import name 'GPT2Config'". hf_gpt2() takes a lock. Each trial is a fresh
# process (a first import), with the second thread starting `delay` seconds later.
RACE = """
import sys, threading, time
mode, delay, errs = sys.argv[1], float(sys.argv[2]), []
def go(wait):
    time.sleep(wait)
    try:
        if mode == "locked":
            from gpt2_model import hf_gpt2; hf_gpt2()
        else:
            from transformers import GPT2Config, GPT2LMHeadModel
    except Exception as e:
        errs.append(type(e).__name__)
ts = [threading.Thread(target=go, args=(w,)) for w in (0, delay)]
[t.start() for t in ts]; [t.join() for t in ts]
print(len(errs))
"""
race = lambda mode, delay: int(subprocess.run([sys.executable, "-c", RACE, mode, str(delay)], capture_output=True, text=True,
                                               cwd=pathlib.Path(__file__).parent).stdout.strip())
assert sum(race("plain", d) for d in (0.1, 0.3)) > 0, "control: the plain import did not fail, so this race check proves nothing here"
assert sum(race("locked", d) for d in (0.1, 0.3, 0.6)) == 0, "two sessions importing transformers at once failed"
here = pathlib.Path(__file__).parent  # and nothing may import transformers around the lock
assert not re.search(r"^\s*(from|import) transformers", (here / "app.py").read_text(), re.M), "app.py imports transformers directly"

at = AppTest.from_file("app.py", default_timeout=900).run()
assert not at.exception, at.exception
assert [t.label for t in at.tabs] == ["1 · Target", "2 · Model", "3 · Sample", "4 · Train", "5 · Optimization", "6 · Training settings", "7 · Data parallel (DDP)", "8 · Data and evaluation", "9 · Results", "Recipe · 做法", "Study notes · 筆記"]
# A forward/backward pair repeats together. Clearing, preparing and updating stay outside.
charts = [[m.value for m in tab.markdown if 'class="training-loop"' in m.value] for tab in at.tabs[3:7]]
assert list(map(len, charts)) == [1, 1, 2, 1]
for chart, passes, phase in zip(sum(charts, []), [1, 1, 1, 32, 4],
                                ["loss.backward()", "unscale → clip", "clip → set LR", "loss ÷ 32", "loss ÷ 4"]):
    diagrams = ET.fromstring(chart).findall("svg")
    assert [svg.get("class") for svg in diagrams] == ["wide", "narrow"]
    for svg in diagrams:
        labels = " ".join(svg.itertext())
        assert phase in labels and re.findall(r"× (\d+)", labels) == ["1", str(passes), str(passes), "1", "1"]
        assert len(svg.findall("rect")) == 5
        assert len(svg.findall("path[@transform]")) >= 4  # arrowheads
        assert len(svg.findall("polygon")) == int(passes > 1)
        if passes > 1:
            assert f"{passes} passes?" in labels and "Yes" in labels and "No" in labels
            assert len(svg.findall("path[@transform]")) == 6
            assert any("Q" in path.get("d") for path in svg.findall("path")), "missing return path"
intro = next(m.value for m in at.markdown if "Karpathy's lecture" in m.value)
assert all(s in intro for s in ("Sections 1–4", "A100", "T4")), intro
assert any("第一至四節" in c.value and "跟著影片" in c.value for c in at.caption)
assert all(not re.search("[一-龯]", h.value) for h in [*at.header, *at.subheader])
assert all(not re.search(r"^#{1,3} .*[一-龯]", m.value, re.M) for m in at.markdown)
class Joined:  # Section 3's three tabs read in order, as one
    def __init__(self, tabs): self.tabs = tabs
    def __getattr__(self, name): return [x for tab in self.tabs for x in getattr(tab, name)]
third = Joined(at.tabs[5:8])
assert [[h.value[:2] for h in tab.subheader] for tab in at.tabs[5:9]] == [["01", "02", "03", "04", "05"], ["06"], ["07", "08", "09"], ["10", "11", "12", "13"]]
# Each tab's video links run forward in time, so the steps follow the lecture's order
for tab in at.tabs[5:9]:
    times = [int(t) for c in tab.caption for t in re.findall(r"&t=(\d+)s", c.value)]
    starts = [times[0]] + [t for t in times[1:] if t != 10594]  # G2 looks back to the exit warning shown at 2:56:34
    assert starts == sorted(starts), starts
assert any(h.value == "05 · Gradient accumulation" for h in at.tabs[5].subheader)
assert any(c.value == "梯度累積" for c in at.tabs[5].caption)
assert any("Overfit one batch" in m.value and "Karpathy's checks, in one list" in m.value for m in at.markdown), "the Recipe tab is empty"
# The paper's Table 2: counted with GPT-1's vocabulary, each size rounds to the printed number; the true count does not (control)
paper = next(d.value for d in at.dataframe if "paper, Table 2" in d.value.columns)
for printed, guess, true in paper[["paper, Table 2", "with GPT-1's 40,478 tokens", "counted here"]].itertuples(index=False):
    want = int(printed.rstrip("M"))
    assert math.floor(float(guess.rstrip("M").replace(",", "")) + 0.5) == want, (printed, guess)
    assert round(int(true.replace(",", "")) / 1e6) != want, (printed, true)
# GPT-3 Small: the same class with GPT-3's 2,048-token context must round to Table 2.1's 125M (control: 1,024 does not)
n3 = int(next(m.value for m in at.metric if m.label.startswith("our class with a 2,048")).replace(",", ""))
assert round(n3 / 1e6) == 125 and round(124_439_808 / 1e6) != 125, n3
# The gradient on its way down: GPT-2's residual path alone passes the top gradient unchanged; the 2017 path does not (control)
at.button(key="flow_btn").click().run()
assert not at.exception, at.exception
flow = next(d.value for d in at.dataframe if "GPT-2, path only: size vs top" in d.value.columns)
assert set(flow["GPT-2, path only: size vs top"]) == {"×1.000"} and set(flow["GPT-2, path only: cosine"]) == {"1.000"}, flow
assert flow["2017, path only: size vs top"].iloc[-1] != "×1.000", flow  # the embeddings row
# Communicate, then think: attention reaches back (36 pairs for 8 tokens), the MLP stays on the diagonal (8)
deps = [d.value for d in at.dataframe if d.value.shape == (8, 8)]
assert [int((d == "■").to_numpy().sum()) for d in deps] == [36, 8], [int((d == "■").to_numpy().sum()) for d in deps]
# Build GPT's attention against GPT-2's, same weights: same output, 61 matrix multiplications against 4
at.button(key="mha_btn").click().run()
assert not at.exception, at.exception
mha = next(d.value for d in at.dataframe if "matrix multiplications" in d.value.columns)
assert list(mha["matrix multiplications"]) == [61, 4] and mha["parameters"].nunique() == 1, mha
cap = next(c.value for c in at.caption if c.value.startswith("Build GPT's version against GPT-2's"))  # this comparison's own caption
assert "largest difference 0.0e+00" in cap, cap
# Shape boxes: every row of shapes.json shows exactly once across the tabs (a box left out, or a step mapped twice, fails this)
want = sorted(r["code"] + r["shape"] for r in json.loads((here / "shapes.json").read_text())["rows"])
boxes = [d.value for d in at.dataframe if "shape" in d.value.columns and "code" in d.value.columns]
got = sorted(c + s for b in boxes for c, s in zip(b["code"], b["shape"]))
assert len(boxes) == 9 and got == want, (len(boxes), len(got), len(want))
assert "(B, T, C) → (B, T, 3C)" in set(boxes[1]["shape"]), "the Model tab's box has no c_attn row"
# Section 3 has one live proof per topic. The CPU example runs only on request.
assert len(third.subheader) == 9 and "AdamW" in third.subheader[0].value and "HellaSwag" in third.subheader[-1].value
assert all(any(f"&t={t}s" in c.value for c in third.caption) for t in [8095, 8239, 8466, 8519, 8781, 9249, 9602, 10012, 10120, 10219, 10356, 10499, 10594, 10652, 10792, 10865, 10948, 10982, 11133, 11230, 11247, 11303, 11341, 11421, 11655, 12190, 12503])
data = [m.value for m in at.tabs[7].markdown]  # step 07: the video's datasets, then the ones since
assert any("`sample-10BT`" in v and "WebText" in v for v in data) and any("Checked 2026-12-27" in v and "**Paid data.**" in v for v in data), "dataset tables missing"
assert any("`val_loader.reset()`" in v for v in data) and any("| `tok/sec` |" in v and "| `val loss` |" in v for v in data), "step 08 reset note or log table missing"
assert any("val_loader.reset()" in b.value for b in at.tabs[7].code), "step 08 eval code has no reset"
res = " ".join(m.value for m in at.tabs[8].markdown)  # Section 4: baselines from play.ipynb, the four README errata
assert all(k in res for k in ("| 3.2924 | 0.2945 |", "| 0.337 |", "15bba07", "12c1ea8", "41af0d1", "f6d194b")), "Section 4 baselines or errata missing"
assert set().union(*(boxes[i]["where"] for i in (5, 6, 7))) == {r["where"] for r in json.loads((here / "shapes.json").read_text())["rows"] if r["step"].startswith("s3-")}
assert all(len(boxes[i]) for i in (5, 6, 7)) and set(boxes[8]["where"]).isdisjoint(set().union(*(boxes[i]["where"] for i in (5, 6, 7))))
schedule = next(d.value for d in third.dataframe if "exponential" in d.value)
assert list(schedule.step) == [0, 714, 9894, 19073]
assert math.isclose(schedule.cosine.iloc[2], .00033) and math.isclose(schedule.linear.iloc[2], .00033)
assert math.isclose(schedule.exponential.iloc[2], math.sqrt(.0006 * .00006)) and schedule.constant.iloc[-1] == .0006
first = next(m.value for m in at.tabs[5].markdown if "| AdamW setting" in m.value and "`β₁ = 0.9`" in m.value)  # step 01's table
assert "weight_decay" not in first and "fused" not in first, "step 01 runs ahead of the video"
assert any("`weight_decay`" in m.value for m in at.tabs[5].markdown) and any("`fused=True`" in m.value for m in at.tabs[5].markdown)
# The two printed code blocks should run in order in a clean Python interpreter.
a = next(code.value for code in third.code if "grad_a = net.weight.grad.clone()" in code.value)
b = next(code.value for code in third.code if "assert_close(grad_b, grad_a)" in code.value)
toy = next(d.value for d in third.dataframe if "Max |Δgrad| vs A" in d.value.columns)
assert toy["Backward calls"].tolist() == [1, 4, 4]
assert toy["Max |Δgrad| vs A"].iloc[2] < 1e-12 < toy["Max |Δgrad| vs A"].iloc[1]
for divisor, row in [(True, 2), (False, 1)]:
    source = a + "\n" + (b if divisor else b.replace(" / K\n", "\n"))
    assert (" / K\n" in source) == divisor
    result = subprocess.run([sys.executable, "-c", source], text=True, capture_output=True)
    if divisor:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0 and "AssertionError" in result.stderr, result.stderr
    values = [list(map(float, line.split())) for line in result.stdout.splitlines()]
    assert len(values) == 2
    for numbers, index in zip(values, [0, row]):
        assert len(numbers) == 2
        for value, col in zip(numbers, ["Logged loss", "Gradient norm"]):
            assert math.isclose(value, toy[col].iloc[index], abs_tol=1e-12)
# Require the actual diagrams and connections, including the two possible loader outputs.
details = [ET.fromstring(m.value) for m in third.markdown if m.value.startswith('<svg class="ddp-detail"')]
assert [svg.get("data-step") for svg in details] == [
    "launch", "passes", "split", "shift", "gradients", "sync", "report", "cleanup", "boundary"]
for svg, edges in zip(details, (4, 0, 4, 8, 4, 6, 3, 6, 2)):
    assert svg.get("role") == "img" and svg.get("aria-label") and svg.findall("rect")
    assert len(svg.findall("path[@transform]")) == edges
labels = [[t.text for t in svg.findall("text")] for svg in details]
assert [int(r.get("width")) for r in details[1].findall("rect")] == [256, 128, 32]
assert [s for s in labels[2] if "–" in s] == ["0–7", "8–15", "0–7", "8–15", "0–7", "16–23", "8–15", "24–31"]
assert [int(s) for s in labels[3] if s.isdigit()] == list(range(8)) + list(range(1, 9))
assert labels[4].count("g = 4") == 2 and labels[5].count("sync") == 5 and labels[5].count("local") == 3
assert "R0 · log 2" in labels[6] and "reset" in labels[8]
assert "R0 · 16–23" in labels[8] and "R1 · 8–15 again" in labels[8]  # each rank resets on its own check
assert labels[7].count("destroy group") == labels[7].count("init group") == 2
assert labels[7].count("print mean") == labels[7].count("skip print") == 1
cleanup = next(c.value for c in third.code if c.value.startswith("if ddp:\n    dist.init_process_group"))
assert 'finally:\n    if ddp:\n        dist.destroy_process_group()' in cleanup
assert '    if master_process:\n        print' in cleanup
# Show the real launcher, and keep rank 0 visible in both single and distributed cases.
launch = next(c.value for c in third.code if "dist.init_process_group" in c.value)
assert launch in (here / "ddp_demo.py").read_text()
assert all(t in launch for t in ['"RANK" in os.environ', 'master_process = rank == 0', 'torch.cuda.set_device(local_rank)',
                                'model = DDP(', 'dist.destroy_process_group()'])
assert any("torchrun --master-addr=127.0.0.1 --nproc-per-node=2 ddp_demo.py" in c.value for c in third.code)
launches = next(d.value for d in third.dataframe if "LOCAL_RANK" in d.value.columns)
assert launches["RANK"].tolist() == [0, 0, 0, 3] and launches["WORLD_SIZE"].tolist() == [1, 1, 8, 8]
assert launches["DDP"].tolist() == ["Off", "On", "On", "On"]
assert launches["Prints the result"].tolist() == ["Yes", "Yes", "Yes", "No"]
assert any("model.no_sync()" in c.value and "dist.all_reduce(total" in c.value for c in third.code)
micro = next(d.value for d in third.dataframe if "stage" in d.value and "steps" in d.value)
assert micro["steps"].tolist() == [0] * 6 + [1, 1]
assert micro["grad"].iloc[1:5].tolist() == [.5, 0., 1.5, 1.25]
assert micro["w"].iloc[:6].eq(1.).all() and math.isclose(micro["w"].iloc[-1], .99934)
paths = next(d.value for d in third.dataframe if "before clip" in d.value)
assert paths["before clip"].tolist() == [1.25, 1.25, 5., -.25]
assert paths["updated w"][0] == paths["updated w"][1] < 1 < paths["updated w"][3]
assert not any("Not yet covered in the tabs" in m.value for m in at.tabs[10].markdown)
notes = at.tabs[10]
assert all(any(f"&t={t}s" in c.value for c in notes.caption) for t in (8936, 9014, 12402, 12449, 13125))
assert any("sample_rng" in m.value for m in notes.markdown) and any("use_compile = False" in m.value for m in notes.markdown), "notes on sample_rng and compile missing"
assert any("eager_model(xgen)" in b.value for b in notes.code) and any("generator=sample_rng" in b.value for b in notes.code), "notes code missing"
assert any("0.006%" in m.value for m in notes.markdown)
decay_table = next(m.value for m in notes.markdown if "After · :small[更新後]" in m.value and "Gradient · :small[梯度]" in m.value)
rows = [line.split("|")[1:-1] for line in decay_table.splitlines() if line.startswith("| ")][1:]
assert [row[1].strip() for row in rows] == ["0", "0", "`None`"]
assert [float(row[-1]) for row in rows] == [1 - .0006 * .1, 1., 1.]
at.button(key="s3_run").click().run()
assert not at.exception, at.exception
history = next(d.value for d in at.tabs[7].dataframe if "validation" in d.value)
assert len(history) == 8 and history["norm"][0] > 1 and history["validation"].iloc[-1] < history["validation"][0]
scores = next(d.value for d in at.tabs[7].dataframe if "ending NLL" in d.value)
assert len(scores) == 4 and scores["ending NLL"].idxmin() == 3
# SGD, Adam, AdamW (torch.optim's own): with wd 0.1 Adam ends near the L2 minimum h·c/(h + wd); AdamW does not (control); with wd 0 they are equal
def opt_end():
    d = next(d.value for d in at.dataframe if "m (exp_avg)" in d.value.columns)
    return {r["optimizer"]: [float(x) for x in r["w after"].strip("()").split(", ")] for _, r in d.iterrows()}
end, l2 = opt_end(), [h * c / (h + 0.1) for h, c in ((0.02, 3), (4, 2))]
assert max(abs(a - b) for a, b in zip(end["Adam"], l2)) < 0.05 and abs(end["AdamW"][0] - l2[0]) > 1, (end, l2)
at.slider(key="opt_wd").set_value(0.0).run()
assert not at.exception, at.exception
end0 = opt_end()
assert end0["Adam"] == end0["AdamW"] != end["Adam"], end0
# Optimization tab: float16 overflows at 70,000 while bfloat16 keeps it (control: float32 keeps it exactly), and the four timing buttons run
at.number_input(key="fmt_x").set_value(70000.0).run()
fmt_t = next(d.value for d in at.dataframe if "value_kept" in d.value.columns).set_index("format")["value_kept"]
assert fmt_t["float16"] == "inf" and fmt_t["bfloat16"] == "70144" and fmt_t["float32"] == "70000", fmt_t
at.button(key="sp_spec").click().run()
assert not at.exception and any("TFLOPS" in str(v) for d in at.dataframe if "result" in d.value.columns for v in d.value["result"]), at.exception
for key, shows in (("sp_sync", "finished after"), ("sp_flash", "largest difference"), ("sp_nice", "50,304 rows")):
    at.button(key=key).click().run()  # each result shows only in the run its button was pressed
    assert not at.exception and any(shows in c.value for c in at.caption), (key, at.exception)
# "What we have added so far": 8 steps at the end of the Train tab, 14 at the end of the Optimization tab
added = [d.value for d in at.dataframe if "where_to_see_it" in d.value.columns]
assert [len(d) for d in added] == [8, 14] and set(added[1]["kind"]) == {"setup", "check", "better", "faster"}, [len(d) for d in added]


def fused(kernel):  # one loop that loads the input once and stores the output once, with no local path in it
    return kernel.count("in_ptr0[") == 1 and kernel.count("out_ptr0[") == 1 and "#include" not in kernel and "/var/folders" not in kernel


def fa_ok(df):  # FlashAttention 1 and 2 match the four lines exactly, and each writes less than the one before it
    w = [int(x.replace(",", "")) for x in df["written"]]
    return all(float(x) < 1e-12 for x in df["max_difference"][1:]) and w[2] < w[1] < w[0]


at.button(key="sp_compile").click().run()
assert not at.exception, at.exception
kernel = next(c.value for c in at.code if "out_ptr0" in c.value)
assert fused(kernel) and not fused(kernel + "\nout_ptr0[0] = tmp1;"), kernel  # control: a second store means the fusion was lost
assert len(next(d.value for d in at.dataframe if "version" in d.value.columns)) == 3
at.button(key="sp_fa").click().run()
assert not at.exception, at.exception
fa_df = next(d.value for d in at.dataframe if "O_divisions" in d.value.columns)
planted = fa_df.copy(); planted.loc[2, "written"] = planted.loc[0, "written"]
assert fa_ok(fa_df) and not fa_ok(planted), fa_df  # control: FlashAttention 2 writing as much as the four lines must fail
# autocast, traced op by op on the CPU in bfloat16: the Linear layers drop to bfloat16, LayerNorm and the weights stay float32
at.radio(key="ac_dt").set_value("bfloat16").run()
at.button(key="sp_trace").click().run()
ac = next(d.value for d in at.dataframe if "runs_in" in d.value.columns).set_index("operation")["runs_in"]
assert ac["Linear (with bias)"] == "bfloat16" and ac["LayerNorm"] == "float32" and ac["weights"] == "float32", ac
# the step log: 10 rows, the first marked warm-up, no wrong starting loss and no NaN on a fresh model
at.button(key="sp_log").click().run()
log_df = next(d.value for d in at.dataframe if "tok_s" in d.value.columns)
assert len(log_df) == 10 and log_df["flags"][0].startswith("warmup") and not log_df["flags"].str.contains("init|nonfinite").any(), log_df
at.button(key="speed_btn").click().run()
assert not at.exception, at.exception
tok_s = float(next(m.value for m in at.metric if m.label.startswith("tokens per second")).replace(",", ""))
assert tok_s > 0, tok_s

at.sidebar.button(key="load_btn").click().run()
assert not at.exception, at.exception  # loading OpenAI's weights into our class must not fail
at.button(key="shakes_btn").click().run()
assert any("preview only" in c.value and "B = 4, T = 32" in c.value for c in at.tabs[3].caption)
logit_diff = float(next(m.value for m in at.metric if m.label.startswith("largest logit difference")))
assert logit_diff < 1e-3, logit_diff
# a button's result shows only in the run where it was pressed, so check each one right after its click
at.slider(key="steps").set_value(3).run()
at.button(key="train_btn").click().run()
assert not at.exception, at.exception
assert any("same batch (overfit)" in c.value for c in at.caption), "no training result rendered"
# On the first AdamW step the bias-corrected moments are g and g². Recompute the scalar update from the displayed values.
proof = next(c.value for c in at.caption if "First AdamW update" in c.value)
g, before, after = map(float, re.findall(r"-?\d+\.\d+", proof))
def first_update(w):
    return math.isclose(w, before * (1 - 3e-4 * 0.01) - 3e-4 * g / (abs(g) + 1e-8), abs_tol=2e-8)
assert g != 0 and first_update(after) and not first_update(before), proof
at.button(key="gen").click().run()
assert not at.exception, at.exception
assert sum(t.value.startswith("> Hello, I'm a language model,") for t in at.text) == 5, "expected 5 samples"
at.button(key="gen_rand").click().run()
assert not at.exception, at.exception
assert sum(t.value.startswith("> Hello, I'm a language model,") for t in at.text) == 2, "expected 2 random-model samples"
print(f"ok: {len(at.tabs)} tabs render, the paper's 4 sizes fit the GPT-1-vocabulary guess, {tok_s:,.0f} tokens/s at full size, logits match Hugging Face to {logit_diff:.1e}, training and sampling ran")
