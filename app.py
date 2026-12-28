"""Let's reproduce GPT-2 (124M), Sections 1–3, as a runnable study app.

Follows Andrej Karpathy's video https://www.youtube.com/watch?v=l8pRSuU81PU and his code https://github.com/karpathy/build-nanogpt.
Run:  streamlit run app.py
OpenAI's 124M weights (about 550 MB) download from Hugging Face the first time you press "Load OpenAI's weights";
tiny Shakespeare (1.1 MB) downloads the first time the Train tab needs it. Neither is stored in this repository.
"""
import inspect
import json
import math
import pathlib
import textwrap
import time
import urllib.request

import altair as alt
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

import ddp_demo
import flash_attention as fa
import section3 as s3
from steplog import StepLog
from gpt2_model import GPT, GPTConfig, SIZES, TRANSPOSED, Block, CausalSelfAttention, MultiHeadAttention, copy_heads, DataLoaderLite, from_pretrained, generate_topk, hf_gpt2, n_params

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data" / "input.txt"
SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
HF_NAME = "openai-community/gpt2"
VIDEO = "https://www.youtube.com/watch?v=l8pRSuU81PU"
PAPER_TABLE = {"gpt2": "117M", "gpt2-medium": "345M", "gpt2-large": "762M", "gpt2-xl": "1542M"}  # the paper's Table 2, page 4
PAPER = "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf"
GPT3_PAPER = "https://arxiv.org/abs/2005.14165"
# GPT-3 paper, Table 2.1 (page 8): GPT-3 Small. All its models use a 2,048-token context (section 2.1).
GPT3_SMALL = {"params": "125M", "n_layer": 12, "n_embd": 768, "n_head": 12, "batch_tokens": "0.5M", "lr": 6e-4, "n_ctx": 2048}
OPENAI_NAME = {"gpt2": "124M", "gpt2-medium": "355M", "gpt2-large": "774M", "gpt2-xl": "1558M"}  # openai/gpt-2's download_model.py
GPT1_VOCAB = 40478  # GPT-1's vocabulary (Hugging Face's openai-gpt config)
# Read off the video's screen, not measured here: losses on the same validation text (3:43:05), one pass of ~10B tokens
# The 2017 Transformer (redrawn after Figure 1 of Vaswani et al.) and GPT-2, drawn by the study page's arch_svg.py
ARCH = {k: (HERE / "diagrams" / f"arch-{k}.svg").read_text() for k in ("2017", "gpt2")}
FINISH = {"gpt2": 3.2924, "run_10b": 3.0726, "run_40b": 2.9478, "steps": 19_073, "tokens_per_step": 524_288}

st.set_page_config(page_title="Reproduce GPT-2 (124M)", layout="wide", initial_sidebar_state="expanded")


def chapter(seconds, title):
    h, m, s = seconds // 3600, seconds // 60 % 60, seconds % 60
    english, _, translation = title.partition(" · ")
    link = f"▶ [{h}:{m:02d}:{s:02d}]({VIDEO}&t={seconds}s) {english}"
    st.caption(f"{link}  ·  :small[{translation}]" if translation else link)


@st.cache_resource
def encoding():
    import tiktoken
    return tiktoken.get_encoding("gpt2")


@st.cache_resource(show_spinner="Loading OpenAI's GPT-2 (124M): about 550 MB from Hugging Face the first time…")
def pretrained():
    _, GPT2LMHeadModel = hf_gpt2()
    hf = GPT2LMHeadModel.from_pretrained(HF_NAME).eval()
    return hf, from_pretrained(hf.state_dict()).eval()


@st.cache_resource(show_spinner="Building a randomly initialised GPT-2 (124M)…")
def random_init_state():
    torch.manual_seed(1337)
    return GPT(GPTConfig()).state_dict()


@st.cache_data(show_spinner="Downloading tiny Shakespeare (1.1 MB)…")
def shakespeare():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(SHAKESPEARE_URL, DATA)
    return DATA.read_text(encoding="utf-8")


def random_model(device="cpu"):
    m = GPT(GPTConfig())
    m.load_state_dict(random_init_state())  # the same random start every time
    return m.to(device)


@st.cache_resource(show_spinner=False)
def random_display_model():
    return random_model().eval()  # shared by the boxes that only read it; training builds fresh copies


def weights():
    """OpenAI's model and ours, or None until the sidebar button has been pressed."""
    if not st.session_state.get("load"):
        st.info("This part uses OpenAI's released weights: press **Load OpenAI's weights** in the sidebar.")
        return None
    return pretrained()


# ---------------------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Reproduce GPT-2 (124M)")
    st.caption("Sections 1–4 · 0:00–4:01:26.  \n第一至四節。")
    if st.button("Load OpenAI's weights", key="load_btn", disabled=bool(st.session_state.get("load"))):
        st.session_state["load"] = True
    st.caption("Loaded ✓" if st.session_state.get("load") else "Not loaded")
    auto = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = st.selectbox("Training device", ["cpu", auto] if auto != "cpu" else ["cpu"], index=0, key="device")
    if device == "mps":  # measured 2026-11-28 on PyTorch 2.1.2: the loss matched the CPU's, the gradients did not
        st.warning("With PyTorch 2.1.2, training on `mps` gave wrong gradients: the classifier's gradient into the last "
                   "LayerNorm came out about 20× off the CPU's. The CPU is slower but right.")
    st.caption(f"PyTorch {torch.__version__} · auto-detected: `{auto}` · comparisons and sampling run on the CPU")

st.title("Let's reproduce GPT-2 (124M)")
st.markdown(f"In Sections 1–4 of [Karpathy's lecture]({VIDEO}), build GPT-2, sample text, speed up training, check each update and compare the results. "
            "Run the experiments here and compare your results with the recorded A100 and T4 timings.")
st.caption("跟著影片第一至四節建出 GPT-2、取樣生成文字、加速訓練、檢查每次更新，並比較結果。你可以在這裡執行實驗，和影片的 A100 及 Colab 的 T4 計時紀錄比較。")
VALLEY = {"h": [0.02, 4.0], "c": [3.0, 2.0], "w0": [-2.5, -1.0], "steps": 100}  # the study page's examples.json "optim" valley


@st.cache_data
def valley_runs(lr_sgd, lr_adam, wd, beta2):
    """torch.optim's own SGD, Adam and AdamW on L = ½ Σ h (w − c)²: each step's w, gradient, m, v, and the w it led to."""
    h, c = torch.tensor(VALLEY["h"], dtype=torch.float64), torch.tensor(VALLEY["c"], dtype=torch.float64)
    out = {}
    for name, make in [("SGD", lambda p: torch.optim.SGD(p, lr=lr_sgd, weight_decay=wd)),
                       ("Adam", lambda p: torch.optim.Adam(p, lr=lr_adam, betas=(0.9, beta2), weight_decay=wd)),
                       ("AdamW", lambda p: torch.optim.AdamW(p, lr=lr_adam, betas=(0.9, beta2), weight_decay=wd))]:
        w = torch.tensor(VALLEY["w0"], dtype=torch.float64, requires_grad=True)
        opt, rows = make([w]), []
        for _ in range(VALLEY["steps"]):
            before = w.detach().clone()
            opt.zero_grad()
            (0.5 * (h * (w - c) ** 2).sum()).backward()
            g = w.grad.clone()
            opt.step()
            st_ = opt.state[w]  # SGD without momentum keeps no m or v
            rows.append({"w": before.tolist(), "g": g.tolist(), "m": st_.get("exp_avg", torch.tensor([])).tolist(),
                         "v": st_.get("exp_avg_sq", torch.tensor([])).tolist(), "w1": w.detach().tolist()})
        out[name] = rows
    return out


def valley_chart(runs, t, wd):
    """The valley's contours, each optimizer's path up to step t, the minimum, and (with wd) the L2 minimum."""
    X, Y = alt.Scale(domain=[-3, 4]), alt.Scale(domain=[-1.5, 4.5])
    COLORS = alt.Scale(domain=["SGD", "Adam", "AdamW"], range=["#e45756", "#b279a2", "#4c9be8"])
    xy = dict(x=alt.X("w1", scale=X, title="w1 (flat)"), y=alt.Y("w2", scale=Y, title="w2 (steep)"))
    ell = pd.DataFrame([{"level": k, "i": i, "w1": VALLEY["c"][0] + math.sqrt(2 * k / VALLEY["h"][0]) * math.cos(i * math.pi / 60),
                         "w2": VALLEY["c"][1] + math.sqrt(2 * k / VALLEY["h"][1]) * math.sin(i * math.pi / 60)}
                        for k in (0.01, 0.05, 0.2, 0.6, 1.5, 4, 10) for i in range(121)])
    paths = pd.DataFrame([{"optimizer": k, "step": i, "w1": w[0], "w2": w[1]}
                          for k, r in runs.items() for i, w in enumerate([VALLEY["w0"]] + [x["w1"] for x in r[:t]])])
    marks = [{"mark": "minimum", "w1": VALLEY["c"][0], "w2": VALLEY["c"][1]}]
    if wd:
        marks.append({"mark": "L2 minimum", **{f"w{i + 1}": h * c / (h + wd) for i, (h, c) in enumerate(zip(VALLEY["h"], VALLEY["c"]))}})
    return (alt.Chart(ell).mark_line(color="gray", opacity=0.35, clip=True).encode(**xy, detail="level", order="i")
            + alt.Chart(paths).mark_line(clip=True).encode(**xy, color=alt.Color("optimizer", scale=COLORS), order="step")
            + alt.Chart(paths.groupby("optimizer").tail(1)).mark_circle(size=70, clip=True).encode(**xy, color=alt.Color("optimizer", scale=COLORS))
            + alt.Chart(pd.DataFrame(marks)).mark_point(size=90, color="gray", clip=True).encode(**xy, shape="mark")).properties(height=380)


SHAPES = json.loads((pathlib.Path(__file__).parent / "shapes.json").read_text())["rows"]  # written by the study page's shapes.py


def shape_box(steps, label):
    """This tab's Shape box: every tensor shape its code makes or changes, measured on the real model by shapes.py."""
    rows = [r for r in SHAPES if r["step"] in steps]
    english, _, translation = label.partition(" · ")
    st.markdown(f"**Shape** · {english} · B rows · T positions · C 768 · nh 12 heads · hs 64 · V 50,257 · k 50")
    st.caption(f"形狀 · {translation}")
    st.dataframe(pd.DataFrame({"where": [r["where"] for r in rows], "≈ time": [r["t"] for r in rows], "code": [r["code"] for r in rows],
                               "shape": [r["shape"] for r in rows], "why": [r["en"] for r in rows], "為甚麼": [r["zh"] for r in rows]}),
                 hide_index=True, height=min(420, 35 * (len(rows) + 1) + 3),
                 column_config={"≈ time": st.column_config.TextColumn(width="small"), "shape": st.column_config.TextColumn(width="large")})


def loop_svg(labels, k, narrow):
    """One train step. Only the path through forward and backward can repeat."""
    repeat = k > 1
    ink, teal, amber = "currentColor", "#139e92", "#d99232"
    if narrow:
        size = "372 510" if repeat else "280 408"
        centers = [(140, y) for y in ([35, 119, 203, 391, 475] if repeat else [35, 119, 203, 287, 371])]
        segments = [(63, 91), (147, 175), (231, 251), (335, 363), (419, 447)] if repeat else [
            (y+28, y+56) for _, y in centers[:-1]]
        arrows = [(140, start, 140, end) for start, end in segments]
    else:
        size = "780 286" if repeat else "780 216"
        y = 89 if repeat else 44
        centers = [(111, y), (359, y), (607, y), (359, 222), (111, 222)] if repeat else [
            (111, y), (390, y), (669, y), (669, 169), (390, 169)]
        arrows = [(211, 89, 259, 89), (459, 89, 507, 89), (607, 117, 607, 174),
                  (500, 222, 459, 222), (259, 222, 211, 222)] if repeat else [
            (211, 44, 290, 44), (490, 44, 569, 44), (669, 72, 669, 141), (569, 169, 490, 169), (290, 169, 202, 169)]
    parts = []

    def text(x, y, label, size=15, color=ink, weight=500):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}">{label}</text>')

    def arrow(d, direction, x, y, color):
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.4"/>'
                     f'<path d="M0 0L-10 -5V5Z" transform="translate({x} {y}) rotate({direction})" fill="{color}"/>')

    for i, (x, y, u, v) in enumerate(arrows):
        arrow(f"M{x} {y}L{u} {v}", 90 if x == u else 180 if x > u else 0, u, v, teal if repeat and i in (1, 2) else ink)
    if repeat:
        x, y, w, h = (140, 293, 111, 42) if narrow else (607, 222, 107, 48)
        parts.append(f'<polygon points="{x-w},{y} {x},{y-h} {x+w},{y} {x},{y+h}" stroke="{teal}" '
                     f'fill="{teal}" fill-opacity=".09" stroke-width="2"/>')
        text(x, y-4, f"{k} passes?", 16, ink, 650)
        text(x, y+16, f"已滿 {k} 輪？", 12)
        if narrow:
            arrow("M251 293H339Q358 293 358 274V138Q358 119 339 119H240", 180, 240, 119, teal)
            text(300, 188, 'No <tspan font-size="12" opacity=".8">否</tspan>', 14)
            text(300, 209, "Next batch", 14)
            text(300, 229, "換下一批", 12)
            text(188, 353, 'Yes <tspan font-size="12" opacity=".8">是</tspan>', 14)
        else:
            arrow("M714 222H741Q762 222 762 201V54Q762 34 742 34H379Q359 34 359 54V61", 90, 359, 61, teal)
            text(558, 23, 'No · Next micro-batch  <tspan font-size="12" opacity=".8">否，換下一批</tspan>', 15)
            text(482, 188, 'Yes <tspan font-size="12" opacity=".8">是</tspan>', 14)
    elif not narrow:
        parts.append(f'<ellipse cx="111" cy="169" rx="91" ry="28" fill="{amber}" fill-opacity=".1" stroke="{amber}"/>')
        text(111, 174, 'Next <tspan font-size="12" opacity=".8">下一步</tspan>', 16)
    for i, ((x, y), (label, n, detail)) in enumerate(zip(centers, labels)):
        color = teal if n > 1 else amber if i == 4 else "#8293ac"
        parts.append(f'<rect x="{x-100}" y="{y-28}" width="200" height="56" rx="{28 if i in (0, 4) else 9}" '
                     f'fill="{color}" fill-opacity=".11" stroke="{color}" stroke-width="1.8"/>')
        english, _, translation = label.partition(" · ")
        text(x, y-4, f'{english} × {n} <tspan font-size="12" font-weight="400" opacity=".8">{translation}</tspan>', 16, ink, 650)
        text(x, y+17, detail, 14)
    layout = "narrow" if narrow else "wide"
    return (f'<svg class="{layout}" viewBox="0 0 {size}" width="100%" role="img" text-anchor="middle" '
            f'aria-label="One update attempt · {k} forward/backward pairs · 前向與反向各 {k} 次，嘗試更新一次">'
            + "".join(parts) + "</svg>")


def gradient_plot(runs):
    """Read actual CPU gradients after each backward, before clipping."""
    total = [row["grad"] for row in runs["split"][1:-3]]
    data = pd.DataFrame({"pass": range(1, len(total)+1), "gradient": total,
                         "added": [g-prev for g, prev in zip(total, [0.] + total)]})
    chart = alt.Chart(data).encode(
        x=alt.X("pass:O", title="Backward pass", axis=alt.Axis(labelAngle=0)),
        tooltip=["pass:O", "added:Q", "gradient:Q"])
    bars = chart.mark_bar(size=32, opacity=.5, color="#159f94").encode(
        y=alt.Y("added:Q", title="Gradient"))
    line = chart.mark_line(point=alt.OverlayMarkDef(filled=True, size=80, color="#e99436"), strokeWidth=3, color="#e99436").encode(y="gradient:Q")
    labels = chart.mark_text(dy=-16, fontSize=14, fontWeight=600, color="#d48322").encode(y="gradient:Q", text="gradient:Q")
    reference = alt.Chart(pd.DataFrame({"full": [runs["full"][1]["grad"]]})).mark_rule(
        strokeDash=[5, 4], color="#8795ab").encode(y="full:Q")
    return (bars + reference + line + labels).properties(height=220)


def ddp_detail(step):
    """Small examples for one part of the DDP loop at a time."""
    a, b, warn = "#139e92", "#8988da", "#d99232"
    parts = []

    def label(x, y, value):
        parts.append(f'<text x="{x}" y="{y+5}" fill="currentColor">{value}</text>')

    def box(x, y, w, value, color):
        parts.append(f'<rect x="{x-w//2}" y="{y-15}" width="{w}" height="30" rx="6" '
                     f'fill="{color}" fill-opacity=".14" stroke="{color}" stroke-width="1.6"/>')
        if value is not None:
            label(x, y, value)

    def arrow(d, x, y, color, angle=0):
        parts.append(f'<path d="{d}" stroke="{color}" stroke-width="2" fill="none"/>'
                     f'<path d="M0 0L-8 -4V4Z" fill="{color}" transform="translate({x} {y}) rotate({angle})"/>')

    if step == "launch":
        h, desc = 100, "One torchrun launch starts two workers on two local GPUs."
        box(62, 50, 110, "torchrun", a)
        for r, color in enumerate([a, b]):
            y = 26+48*r
            arrow(f"M117 50H137V{y}H159", 159, y, color)
            box(216, y, 112, f"rank {r}", color)
            arrow(f"M272 {y}H319", 319, y, color)
            box(377, y, 114, f"cuda:{r}", color)
    elif step == "passes":
        h, desc = 126, "At fixed global batch size, each worker runs fewer backward passes as the group grows."
        for i, world in enumerate([1, 2, 8]):
            y = 22+i*41
            k = s3.accum_steps(16, 1024, world)
            label(47, y, "1 worker" if world == 1 else f"{world} workers")
            box(100+4*k, y, 8*k, None, a)
            label(133+8*k, y, f"×{k}")
    elif step == "split":
        h, desc = 246, "Two ranks read identical inputs without partitioning. With a stride of 16, each covers different positions."
        for i, title in enumerate(["Same loader twice · 16 unique inputs", "Split by rank · 32 unique inputs"]):
            label(220, 16+124*i, title)
            for r in range(2):
                y = 52+39*r+124*i
                color = [a, b][r] if i else warn
                label(43, y, f"rank {r}")
                for micro in range(2):
                    start, end = s3.rank_window(r if i else 0, 1+i, 1, 8, micro)
                    box(146+218*micro, y, 124, f"{start}–{end-1}", color)
                arrow(f"M208 {y}H301", 301, y, color)
    elif step == "shift":
        h, desc = 100, "Each input predicts the next token. Position 8 supplies the last target for rank 0."
        for row, name in enumerate(["x", "y"]):
            label(18, 22+56*row, name)
            for j in range(8):
                x = 58+44*j
                box(x+44*row, 22+56*row, 38, j+row, b if j+row == 8 else a)
                if row:
                    arrow(f"M{x} 37L{x+44} 63", x+44, 63, a, 31)
    elif step in ("gradients", "report"):
        log = step == "report"
        h = 108
        desc = ("Both ranks reduce their detached losses. Rank 0 prints the mean." if log else
                "Before clipping, gradients 2 and 6 average to 4 on both replicas.")
        for r, color in enumerate([a, b]):
            y = 26+56*r
            value = f"loss {1+2*r}" if log else f"g = {2+4*r}"
            box(67, y, 124, f"R{r} · {value}", color)
            arrow(f"M129 {y}H145V54H167", 167, 54, color)
            if not log:
                arrow(f"M273 54H300V{y}H326", 326, y, a)
                box(380, y, 106, "g = 4", a)
        box(220, 54, 106, "sum ÷ 2" if log else "mean", a)
        if log:
            arrow("M273 54H310", 310, 54, a)
            box(373, 54, 124, "R0 · log 2", a)
    elif step == "sync":
        h, desc = 124, "Four backward passes. Synchronize every time or only on the last pass."
        for i, name in enumerate(["Default", "Deferred"]):
            y = 54+46*i
            label(43, y, name)
            for j in range(4):
                x = 124+92*j
                sync = i == 0 or j == 3
                if not i:
                    label(x, 16, j+1)
                if j:
                    arrow(f"M{x-57} {y}H{x-35}", x-35, y, a)
                box(x, y, 70, "sync" if sync else "local", b if sync else a)
    elif step == "cleanup":
        h, desc = 248, "Both ranks join the group and average loss. Only rank 0 reports. Both release their group."
        for r, color in enumerate([a, b]):
            x = 105+230*r
            inner = x+38 if not r else x-38
            label(x, 15, f"rank {r}")
            box(x, 49, 174, "init group", color)
            arrow(f"M{x} 64V77H{inner}V89", inner, 89, color, 90)
            arrow(f"M{inner} 119V134H{x}V148", x, 148, color, 90)
            box(x, 163, 174, "print mean" if not r else "skip print", color)
            arrow(f"M{x} 178V204", x, 204, color, 90)
            box(x, 219, 174, "destroy group", color)
        box(220, 104, 216, "all-reduce · loss", a)
    elif step == "boundary":
        h, desc = 132, ("33 tokens: each rank checks from its own position. Rank 0 continues at 16; "
                        "rank 1, at 24, needs 41 tokens and returns to 8.")
        box(110, 27, 190, "R0 · 0–7", a)
        box(330, 27, 190, "R1 · 8–15", b)
        arrow("M110 42V84", 110, 84, a, 90)
        arrow("M330 42V84", 330, 84, warn, 90)
        label(150, 63, "next")
        label(372, 63, "reset")
        box(110, 102, 190, "R0 · 16–23", a)
        box(330, 102, 190, "R1 · 8–15 again", warn)
    else:
        raise ValueError(step)
    st.markdown(f'<svg class="ddp-detail" data-step="{step}" role="img" aria-label="{desc}" viewBox="0 0 440 {h}" '
                'style="display:block;width:100%;max-width:580px;margin:auto" text-anchor="middle" font-size="16" '
                'font-weight="550">' + "".join(parts) + '</svg>', unsafe_allow_html=True)


def training_loop(version):
    """Trace one attempted update, including the micro-batch loop when present."""
    repeats = version in ("accum", "ddp")
    k = s3.accum_steps(16, 1024, 8 if version == "ddp" else 1) if repeats else 1
    forward, backward = "logits → loss", "loss.backward()"
    prepare, update = "Fixed LR · 固定步幅", "w, m, v"
    if version == "speed":
        forward, backward = "autocast → loss", "scaled loss"
        prepare, update = "unscale → clip", "scaler.step"
    elif version != "train":
        prepare, update = "clip → set LR", "w, m, v · decay"
        if repeats:
            forward, backward = f"loss ÷ {k}", "sync on last pass" if version == "ddp" else ".grad += g"
    labels = [("Clear · 清空", 1, "zero_grad"), ("Forward · 前向", k, forward),
              ("Backward · 反向", k, backward), ("Prepare · 準備", 1, prepare), ("AdamW · 更新", 1, update)]
    st.markdown('<div class="training-loop" style="container-type:inline-size;width:100%">'
                '<style>.training-loop svg{display:block;margin:auto;max-width:940px}.training-loop svg.narrow{display:none}'
                '@container (max-width:620px){.training-loop svg.wide{display:none}.training-loop svg.narrow{display:block;max-width:385px}}</style>'
                + loop_svg(labels, k, False) + loop_svg(labels, k, True) + '</div>', unsafe_allow_html=True)
    if repeats:
        st.markdown(f"Repeat forward and backward together {k} times per rank with B = 16 and T = 1,024. Use a fresh micro-batch each time."
                    + (" DDP averages gradients on the last backward." if version == "ddp" else ""))
        st.caption(f"每個程序做 {k} 輪前向與反向，每輪換一個小批次。"
                   + ("最後一次反向才跨程序平均梯度。" if version == "ddp" else ""))
    elif version == "speed":
        st.markdown("FP16 example · An overflow skips the update. BF16 typically skips scaling.")
        st.caption("半精度範例遇到溢位時跳過更新。BF16 通常省去縮放。")
    elif version == "train":
        st.markdown("One batch per update. Reuse it to test memorization or fetch a fresh one.")
        st.caption("每步一批。重複同一批測試記憶能力，或逐步換批。")
    else:
        st.markdown("Before accumulation · Clip once and choose the current learning rate before AdamW.")
        st.caption("加入梯度累積前，每批裁剪一次，設定當步學習率後再更新。")


t_target, t_model, t_sample, t_train, t_speed, t_s3, t_ddp, t_eval, t_results, t_recipe, t_notes = st.tabs(["1 · Target", "2 · Model", "3 · Sample", "4 · Train", "5 · Optimization", "6 · Training settings", "7 · Data parallel (DDP)", "8 · Data and evaluation", "9 · Results", "Recipe · 做法", "Study notes · 筆記"])

# ---------------------------------------------------------------------------------------------------- 1 · Target
with t_target:
    st.subheader("What “124M” counts")
    st.caption("「124M」數的是甚麼")
    chapter(0, "intro: Let’s reproduce GPT-2 (124M)")
    shape_box({"target-1", "target-2"}, "every reshape in this tab · 本頁的每個形狀")
    st.caption("**state_dict**: PyTorch's dictionary from each weight's name, such as `transformer.wte.weight`, to its tensor. "
               "It holds the model's numbers but none of its code. Loading OpenAI's weights means copying each tensor into our model "
               "under the same name; the tensor names in the table below are those keys. · **state_dict**：PyTorch 的字典，由每個權重的名字"
               "（例如 `transformer.wte.weight`）對應到它的張量；只有模型的數字，沒有程式碼。載入 OpenAI 的權重，就是按相同名字把每個張量"
               "複製進我們的模型；下表的張量名字就是這些鍵。")
    c1, c2 = st.columns([1, 2])
    size = c1.selectbox("Size", list(SIZES), key="size")
    tied = c1.checkbox("wte and lm_head share one tensor (GPT-2)", True, key="tied")
    with torch.device("meta"):  # shapes only: nothing is allocated
        m = GPT(GPTConfig(tie=tied, **SIZES[size]))
    groups = {}
    for k, p in m.named_parameters():
        name = k.replace("transformer.", "")
        name = "h.*." + name.split(".", 2)[2] if name.startswith("h.") else name
        groups.setdefault(name, [list(p.shape), 0])[1] += p.numel()
    total = n_params(m)
    c1.metric("parameters", f"{total:,}")
    c1.caption("`n_head` changes nothing here: the heads split the same matrices.")
    c2.dataframe(pd.DataFrame([dict(tensor=k, shape=" × ".join(map(str, s)), count=n, share=f"{n / total:.1%}") for k, (s, n) in groups.items()]),
                 hide_index=True, width="stretch", height=420)
    st.markdown(f"**The paper's numbers.** Table 2 of [the GPT-2 paper]({PAPER}) (Radford et al., 2019, page 4) lists 117M, 345M, 762M "
                "and 1542M, and Karpathy says that table is wrong. **Side note: OpenAI's correction.** The README of OpenAI's "
                "[gpt-2 repository](https://github.com/openai/gpt-2) later says its original counts, in the blog posts and the paper, came "
                "from an error; its download script names the checkpoints 124M, 355M, 774M and 1558M. OpenAI does not say what the error was. "
                f"One guess fits all four (our arithmetic, not OpenAI's): count the same models with GPT-1's vocabulary of {GPT1_VOCAB:,} tokens.")
    st.caption("論文表 2 寫 117M、345M、762M、1542M，Karpathy 說表格錯了。OpenAI 的 gpt-2 程式庫後來註明原本的數目出自一個錯誤，"
                "下載程式改稱 124M、355M、774M、1558M。OpenAI 沒說是甚麼錯誤；用 GPT-1 的詞彙表去數，四個都對得上（這是我們的算術，不是 OpenAI 的說法）。")
    rows = []
    for name in SIZES:
        with torch.device("meta"):
            true, guess = n_params(GPT(GPTConfig(**SIZES[name]))), n_params(GPT(GPTConfig(vocab_size=GPT1_VOCAB, **SIZES[name])))
        rows.append({"size": name, "paper, Table 2": PAPER_TABLE[name], "OpenAI's later name": OPENAI_NAME[name],
                     "counted here": f"{true:,}", f"with GPT-1's {GPT1_VOCAB:,} tokens": f"{guess / 1e6:,.1f}M"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown(f"**The second paper.** GPT-2's paper leaves out many training details, so Karpathy also reads the GPT-3 paper, "
                f"[Language Models are Few-Shot Learners]({GPT3_PAPER}) (Brown et al., 2020). Its models keep GPT-2's architecture, apart from "
                "some sparse attention layers, and its Table 2.1 (page 8) gives concrete settings. Section 3 borrows GPT-3 Small's batch of "
                "0.5M tokens and learning rate 6e-4.")
    st.caption("GPT-2 論文缺少很多訓練細節，所以 Karpathy 也參考 GPT-3 論文：架構與 GPT-2 相同"
                "（除了部分稀疏注意力層），表 2.1 給出具體設定；第三節借用 GPT-3 Small 的 0.5M token 批次和學習率 6e-4。")
    with torch.device("meta"):
        n3 = n_params(GPT(GPTConfig(block_size=GPT3_SMALL["n_ctx"])))
    c = st.columns(4)
    c[0].metric("GPT-3 Small, Table 2.1", GPT3_SMALL["params"])
    c[1].metric("shape", f"{GPT3_SMALL['n_layer']} layers · {GPT3_SMALL['n_embd']} wide · {GPT3_SMALL['n_head']} heads")
    c[2].metric(f"our class with a {GPT3_SMALL['n_ctx']:,}-token context", f"{n3:,}")
    c[3].metric("batch · learning rate", f"{GPT3_SMALL['batch_tokens']} tokens · {GPT3_SMALL['lr']:g}")
    st.caption(f"The only change is the longer position table: {GPT3_SMALL['n_ctx'] - 1024:,} more rows of 768. "
               "That is why GPT-2's 124M becomes GPT-3 Small's 125M. · 唯一的分別是位置表更長，所以 124M 變成 125M。")

    st.subheader("The finish line: a validation loss to beat")
    st.caption("終點線：要打敗的驗證損失")
    chapter(0, "intro: Let’s reproduce GPT-2 (124M)")
    chapter(13385, "SECTION 4: results in the morning! GPT-2, GPT-3 repro")
    one_pass = FINISH["steps"] * FINISH["tokens_per_step"]
    st.markdown("About two minutes in, Karpathy shows the curve to expect: validation loss falling fast, then slowly. That plot's axis "
                "runs from 2.8 to 3.6 and ends at 2.905; the curve enters at the top only because the axis is cut there. A loss compares "
                "only on the same text, so the numbers that count are at the end of the video, all on the same validation text. "
                f"Our finish line: below {FINISH['gpt2']}, OpenAI's GPT-2 124M on that text.")
    st.caption("終點線：在相同驗證文字上，損失低於 "
                f"OpenAI GPT-2 124M 的 {FINISH['gpt2']}。")
    st.dataframe(pd.DataFrame([
        {"model": "untrained, every token equally likely: ln 50257", "validation loss": f"{math.log(50257):.2f}", "source": "computed here"},
        {"model": "OpenAI's GPT-2 124M (the red dashed line)", "validation loss": f"{FINISH['gpt2']}", "source": "video, 3:43"},
        {"model": f"Karpathy, 10B tokens: one pass of {FINISH['steps']:,} steps, about 2 hours on 8 A100s", "validation loss": f"{FINISH['run_10b']}", "source": "video, 3:43"},
        {"model": "Karpathy, 40B tokens: four passes overnight, about 8 hours", "validation loss": f"{FINISH['run_40b']}", "source": "video, 3:49"},
    ]), hide_index=True, width="stretch")
    if st.button(f"How long would one pass take here? Time 3 full-size training steps on {device}", key="speed_btn"):
        torch.manual_seed(1337)
        model = random_model(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        B, T = 4, 1024
        for i in range(4):  # one warm-up step, then three timed ones
            if i == 1:
                t0 = time.time()
            x, y = torch.randint(0, 50257, (2, B, T)).to(device)  # timing does not depend on the text
            opt.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            opt.step()
            loss.item()  # waits for the device
        tok_s = B * T * 3 / (time.time() - t0)
        c = st.columns(3)
        c[0].metric(f"tokens per second ({device}, float32, B = 4, T = 1024)", f"{tok_s:,.0f}")
        c[1].metric("one pass, 10B tokens", f"{one_pass / tok_s / 86400:.1f} days")
        c[2].metric("four passes, 40B tokens", f"{4 * one_pass / tok_s / 86400:.1f} days")
        st.caption("Section 2's speed-ups (TF32, bfloat16, torch.compile, flash attention, 8 GPUs) are what turn days into hours.")

    st.subheader("Positions: a learned table")
    st.caption("位置：學出來的表")
    chapter(219, "exploring the GPT-2 (124M) OpenAI checkpoint")
    cols = st.multiselect("Columns of wpe (Karpathy plots 150, 200, 250)", list(range(768)), default=[150, 200, 250], key="wpe_cols")
    pos = torch.arange(1024, dtype=torch.float64)
    fixed = pd.DataFrame({f"channel {c}": (torch.sin if c % 2 == 0 else torch.cos)(pos / 10000 ** (2 * (c // 2) / 768)).numpy() for c in cols})
    l, r = st.columns(2)
    l.caption("2017 Transformer: fixed sine and cosine waves · 固定的正弦／餘弦")
    l.line_chart(fixed, height=220)
    r.caption("GPT-2 after training: OpenAI's learned wpe · 訓練後學出的 wpe")
    w = weights()
    if w and cols:
        wpe = w[0].state_dict()["transformer.wpe.weight"]
        r.line_chart(pd.DataFrame({f"channel {c}": wpe[:, c].numpy() for c in cols}), height=220)

        def lag1(v):
            v = v - v.mean()
            return float((v[1:] * v[:-1]).sum() / (v * v).sum())
        noise = torch.randn(1024, generator=torch.Generator().manual_seed(0)) * 0.01
        r.caption(f"std of these columns: {', '.join(f'{wpe[:, c].std():.4f}' for c in cols)} (OpenAI started them at 0.01) · "
                  f"neighbour correlation: {', '.join(f'{lag1(wpe[:, c]):.2f}' for c in cols)} (random noise: {lag1(noise):.2f}). "
                  "Training added structure, not size.")

# ---------------------------------------------------------------------------------------------------- 2 · Model
with t_model:
    st.subheader("From the 2017 Transformer to GPT-2")
    st.caption("由 2017 年的 Transformer 到 GPT-2")
    chapter(827, "SECTION 1: implementing the GPT-2 nn.Module")
    shape_box({"model-1", "model-comm", "model-2", "model-3", "model-4", "model-5"}, "every reshape in this tab · 本頁的每個形狀")
    l, r = st.columns(2)
    l.caption("**2017 Transformer**, redrawn after Figure 1 of [Attention Is All You Need](https://arxiv.org/abs/1706.03762) "
              "(Vaswani et al., 2017, page 3; its first page permits reproducing its figures in scholarly work with attribution). "
              "Dashed: removed in GPT-2. · 按原論文圖 1 重畫；虛線：GPT-2 刪去的部分。")
    l.image(ARCH["2017"], width="stretch")
    r.caption("**GPT-2 (124M)**. The numbered badges are its changes, listed below. · 編號標記是它的改動，見下。")
    r.image(ARCH["gpt2"], width="stretch")
    st.markdown("""
1. **Removed: the encoder.** The 2017 model translated: the encoder read the source sentence. GPT-2 only continues one text.  :small[**刪去 encoder**：GPT-2 只接續一段文字。]
2. **Removed: cross-attention**, the decoder's attention over the encoder's output. Each GPT-2 block keeps two sublayers: masked self-attention and the MLP.  :small[**刪去 cross-attention**：每個 block 只剩遮罩自注意力和 MLP。]
3. **Moved: the LayerNorm, not the Add.** 2017: `LayerNorm(x + Sublayer(x))`. GPT-2: `x + Sublayer(LayerNorm(x))`, with the norm at the input of each sublayer inside the block (`ln_1`, `ln_2`). The residual stream itself is never normalised.  :small[**搬位置的是 LayerNorm，不是 Add**：正規化搬到 block 內每個子層的輸入處。]
4. **Added: `ln_f`**, one more LayerNorm after the last block, before the classifier.  :small[**新增 `ln_f`**：最後一個 block 之後的 LayerNorm。]
5. **Changed: positions** are a learned table, `wpe`, not fixed sinusoids (the 2017 paper found learned ones nearly as good, Table 3, row E).  :small[**位置**改為學出來的表 `wpe`。]
6. **Changed: the MLP** uses GELU instead of ReLU, and is 3,072 wide instead of 2,048. Sizes: 12 blocks × 768 channels × 12 heads, against the 2017 base model's 6 × 512 × 8.  :small[**MLP** 用 GELU 代替 ReLU。]

**Unchanged:** masked self-attention, the feed-forward network in every block, the residual Add, and the classifier sharing its weights with the token table (2017, section 3.4).  :small[**不變**：遮罩自注意力、前饋網絡、殘差 Add、分類器與 token 表共用權重。]
""")
    st.markdown("**The class mirrors the right-hand diagram.** `self.transformer` is an `nn.ModuleDict` (parts reached by name); `h` is an "
                "`nn.ModuleList` (blocks reached by number, so the weights are named `transformer.h.0.…` to `transformer.h.11.…`). "
                "Hugging Face's names exactly, which is what lets OpenAI's weights load by name.")
    st.caption("類別由下而上對應右圖；名字與 Hugging Face 完全相同，才能按名字載入權重。")
    st.code("""class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),  # token table, 50,257 x 768
            wpe = nn.Embedding(config.block_size, config.n_embd),  # position table, 1,024 x 768 (5)
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),  # h[0] ... h[11]
            ln_f = nn.LayerNorm(config.n_embd),                    # the extra LayerNorm (4)
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)  # 768 -> 50,257

class Block(nn.Module):
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))  # LayerNorm first (3), then attention, then Add
        x = x + self.mlp(self.ln_2(x))   # the same around the MLP (6)
        return x""", language="python")
    with torch.device("meta"):  # shapes only
        sd_meta = GPT(GPTConfig()).state_dict()
    parts = [("Token embedding", "transformer.wte."), ("Position table (5)", "transformer.wpe."), ("Block 0: LayerNorm (3)", "transformer.h.0.ln_1."),
             ("Block 0: masked self-attention", "transformer.h.0.attn.c_"), ("Block 0: LayerNorm (3)", "transformer.h.0.ln_2."),
             ("Block 0: MLP (6)", "transformer.h.0.mlp."), ("Final LayerNorm (4)", "transformer.ln_f."), ("Classifier", "lm_head.")]
    st.dataframe(pd.DataFrame([dict(part=name, tensors="; ".join(f"{k.replace('transformer.', '').replace('h.0.', '')} {tuple(v.shape)}" for k, v in sd_meta.items()
                                                                if k.startswith(pre)))
                               for name, pre in parts]), hide_index=True, width="stretch")
    st.caption("Our module's tensors for each box (blocks 1 to 11 repeat block 0). The attention's `attn.bias` is a mask buffer, not a weight, "
               "so it is left out. · 每個方框對應的張量（block 1 至 11 與 block 0 相同）。")

    st.subheader("LayerNorm first: a clean path for the gradient")
    st.caption("LayerNorm 放前面：讓梯度有一條乾淨的路")
    st.markdown("""
- **An addition copies the gradient.** From micrograd: `a + b` has local derivative 1 for both inputs, so `+` hands the incoming
  gradient to each input unchanged. For `y = x + f(x)`: gradient at `x` = gradient at `y` (straight through) + gradient at `y` × `f′(x)` (through the branch).
- **GPT-2: additions only.** From `wte + wpe` up to `ln_f` the stream is `x → x + attn(ln_1(x)) → x + mlp(ln_2(x))`, twelve times, so the gradient at
  the top is copied straight down to the embeddings; the blocks add their own terms on the side.
- **2017: a LayerNorm in the way.** `x = LN(x + f(x))` puts 24 LayerNorms on the stream for 12 layers. Each one rescales the gradient and turns it.
- :small[加法會原樣複製梯度；GPT-2 的殘差流只有加法，所以頂部的梯度直接複製到 embedding，各 block 在旁邊加上自己的一項；2017 年的次序在路上放了 24 個 LayerNorm，每個都會縮放並轉動梯度。]
""")
    st.code("x = x + self.attn(self.ln_1(x))   # GPT-2: the stream x is only ever added to\n"
            "x = x + self.mlp(self.ln_2(x))\n"
            "# 2017: x = self.ln_1(x + self.attn(x)); x = self.ln_2(x + self.mlp(x))", language="python")
    if st.button("Measure the gradient on its way down: 12 layers, random weights and tokens, CPU", key="flow_btn"):
        def gradient_down(model, ids, post, highway):
            x, xs = model.transformer.wte(ids[:, :-1]) + model.transformer.wpe(torch.arange(ids.shape[1] - 1)), []
            for b in model.transformer.h:
                x.retain_grad(); xs.append(x)
                d = x.detach() if highway else x  # highway: cut the branches, so the gradient can only use the residual path
                x = b.ln_1(x + b.attn(d)) if post else x + b.attn(b.ln_1(d))
                d = x.detach() if highway else x
                x = b.ln_2(x + b.mlp(d)) if post else x + b.mlp(b.ln_2(d))
            x.retain_grad(); xs.append(x)
            logits = model.lm_head(x if post else model.transformer.ln_f(x))
            F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1)).backward()
            g = [t.grad.flatten() for t in xs]
            return [v.norm().item() / g[-1].norm().item() for v in g], [F.cosine_similarity(v, g[-1], dim=0).item() for v in g]
        with st.spinner("Four backward passes through 124M parameters…"):
            m, ids = random_model("cpu"), torch.randint(0, 50257, (4, 33), generator=torch.Generator().manual_seed(0))
            runs = {name: gradient_down(m, ids, post, hw) for name, post, hw in
                    [("2017, path only", True, True), ("GPT-2, path only", False, True), ("GPT-2, with the blocks", False, False)]}
        n = len(runs["2017, path only"][0])
        names = ["embeddings"] + [f"block {i + 1} input" for i in range(1, n - 1)] + ["top"]
        flow = pd.DataFrame({"where": names, **{f"{k}: size vs top": [f"×{v:.3f}" for v in r] for k, (r, _) in runs.items()},
                             **{f"{k}: cosine": [f"{v:.3f}" for v in c] for k, (_, c) in runs.items()}}).iloc[::-1]
        st.dataframe(flow, hide_index=True, width="stretch")
        st.caption("Read from the top down. With the branches cut, GPT-2's gradient arrives everywhere as the same vector (×1.000, cosine 1.000); "
                   "the 2017 one is turned at every LayerNorm and rescaled at the embeddings. With the branches on, GPT-2's blocks add a lot at "
                   "initialisation, because each branch's LayerNorm divides by the small starting stream (std about 0.03). · 由上往下讀。")

    st.subheader("Communicate, then think: attention is the reduce, the MLP is the map")
    st.caption("先溝通、再思考")
    st.markdown("""
- **Attention: the tokens communicate.** Position `i`'s output is a weighted sum of value vectors from positions 0…`i`, weights from the data:
  an aggregation, a pooling, a reduce. Information crosses between positions here, and only here.  :small[注意力：token 互相溝通（reduce）。]
- **MLP: each token thinks alone.** The same 768 → 3,072 → 768 function on every position separately: a map.  :small[MLP：每個 token 獨自思考（map）。]
- **Twelve rounds.** Each block communicates, then thinks, and adds the result to the residual stream.  :small[每個 block 先溝通、再思考，再加回殘差流。]
""")

    @st.cache_data(show_spinner=False)
    def dependencies(T=8):
        torch.manual_seed(0)
        blk, xin = Block(GPTConfig()), torch.randn(1, T, 768)
        out = {}
        for name, f in [("attention", lambda x: blk.attn(blk.ln_1(x))), ("MLP", lambda x: blk.mlp(blk.ln_2(x)))]:
            rows = []
            for i in range(T):
                x = xin.clone().requires_grad_()
                (f(x)[0, i] * torch.randn(768)).sum().backward()
                rows.append([bool(x.grad[0, j].abs().max() > 0) for j in range(T)])
            out[name] = rows
        return out
    dep = dependencies()
    toks = [encoding().decode([t]) for t in encoding().encode("Hello, I'm a language model,")]
    c1, c2 = st.columns(2)
    for col, name in [(c1, "attention"), (c2, "MLP")]:
        col.markdown(f"**{name}**: {sum(map(sum, dep[name]))} of {len(toks) ** 2} input → output pairs")
        col.dataframe(pd.DataFrame([["■" if v else "·" for v in row] for row in dep[name]], index=[f"{i}: {t!r}" for i, t in enumerate(toks)],
                                   columns=[f"{i}: {t!r}" for i, t in enumerate(toks)]), width="stretch")  # the prompt has "," twice
    st.caption("Row: an output position; column: an input position; ■: changing that input changes that output (measured with autograd on "
               "block 0, random weights). Attention fills the lower triangle; the MLP only the diagonal. · 行：輸出；列：輸入；■：會受影響。")
    w = weights()
    if w:
        hf = w[0]
        with torch.no_grad():
            att = hf(torch.tensor([encoding().encode("Hello, I'm a language model,")]), output_attentions=True).attentions
        c = st.columns(3)
        layer = c[0].slider("layer", 0, 11, 4, key="att_layer")
        head = c[1].slider("head", 0, 11, 11, key="att_head")
        q = c[2].selectbox("token", list(range(len(toks))), index=len(toks) - 1, format_func=lambda i: f"{i}: {toks[i]!r}", key="att_q")
        wts = att[layer][0, head, q, : q + 1].tolist()
        st.bar_chart(pd.DataFrame({"attention weight": wts}, index=[f"{j}: {toks[j]!r}" for j in range(q + 1)]), height=220)
        first = torch.stack([a[0, :, 1:, 0] for a in att]).mean().item()
        st.caption(f"OpenAI's GPT-2: where token {q} ({toks[q]!r}) looks in layer {layer}, head {head}; it cannot look at later tokens. Averaged over "
                   f"all 144 heads, the later tokens put {first:.1%} of their attention on the first token; the heads worth looking at are the ones "
                   "that don't. Layer 4, head 11 sends almost everything to the token just before. · 平均而言，後面的 token 把大部分注意力放在第一個 token 上。")

    st.subheader("GELU, in the tanh form GPT-2 used")
    xs = torch.linspace(-4, 4, 401, dtype=torch.float64)
    g = pd.DataFrame({"x": xs.numpy(), "ReLU": F.relu(xs).numpy(), "GELU exact": F.gelu(xs).numpy(), "GELU tanh": F.gelu(xs, approximate="tanh").numpy()}).set_index("x")
    st.line_chart(g, height=220)
    grid = torch.arange(-6000, 6001, dtype=torch.float64) / 1000
    d = (F.gelu(grid, approximate="tanh") - F.gelu(grid)).abs()
    x1 = torch.tensor(-1.0, dtype=torch.float64, requires_grad=True)
    F.gelu(x1, approximate="tanh").backward()
    st.caption(f"Largest gap between the tanh form and the exact one: {d.max():.6f} at x = ±{abs(grid[d.argmax()]):.2f}. "
               f"Slope at x = −1: ReLU 0, GELU {x1.grad.item():.3f}, so a gradient still flows.")

    st.subheader("All heads in one module")
    st.caption("所有頭放在一個模組")
    c = st.columns(4)
    B = c[0].number_input("B", 1, 16, 5, key="att_B")
    T = c[1].number_input("T", 1, 256, 8, key="att_T")
    nh = c[2].number_input("n_head", 1, 64, 12, key="att_nh")
    C = c[3].number_input("n_embd", 8, 1536, 768, step=8, key="att_C")
    if C % nh:
        st.error(f"n_embd {C} is not divisible by n_head {nh}: the module's assert stops here.")
    else:
        torch.manual_seed(0)
        att, shapes = CausalSelfAttention(GPTConfig(n_head=int(nh), n_embd=int(C), block_size=max(int(T), 8))), []
        x = torch.randn(int(B), int(T), int(C))
        with torch.no_grad():
            y = att(x, shapes)
            q, k, v = att.c_attn(x).split(int(C), dim=2)
            hs, heads = int(C) // int(nh), []
            for h in range(int(nh)):  # Let's build GPT's way: one head at a time, then concatenate
                s = slice(hs * h, hs * (h + 1))
                a = (q[..., s] @ k[..., s].transpose(-2, -1)) / math.sqrt(hs)
                a = a.masked_fill(torch.tril(torch.ones(int(T), int(T))) == 0, float("-inf")).softmax(-1)
                heads.append(a @ v[..., s])
            y2 = att.c_proj(torch.cat(heads, dim=-1))
        st.dataframe(pd.DataFrame([dict(line=n, shape=tuple(s), numbers=math.prod(s)) for n, s in shapes]), hide_index=True)
        st.caption(f"Batched heads against one head at a time, same weights: largest difference {(y - y2).abs().max():.1e}.")

    st.markdown("""**What changed from Build GPT** (24:54: the separate modules are folded into one; careful transposes and splits make it efficient; the algorithm is the same) · :small[與 Build GPT 相比改了甚麼]

| part | Build GPT: `Head` + `MultiHeadAttention` | GPT-2: `CausalSelfAttention` |
|---|---|---|
| q, k, v | 3 small `nn.Linear` per head (768 → 64), 36 in all | one `c_attn` (768 → 2,304), then `.split(768, dim=2)` |
| the heads | a Python loop over 12 modules | `.view(B, T, 12, 64).transpose(1, 2)`: a batch dimension |
| scores | 12 products (B, T, 64) @ (B, 64, T) | one batched product (B, 12, T, 64) @ (B, 12, 64, T) |
| concatenate | `torch.cat([h(x) for h in self.heads], dim=-1)` | `y.transpose(1, 2).contiguous().view(B, T, C)` |
| causal mask | a `tril` buffer in every head: 12 copies | one `bias` buffer per block |
| dropout | on the weights and the output | none |
| names | `key`, `query`, `value`, `proj` | `c_attn`, `c_proj`, Hugging Face's, so the weights load |
""")
    st.code("""class Head(nn.Module):                         # Build GPT: one module per head
    def forward(self, x):
        k, q = self.key(x), self.query(x)                          # (B, T, hs) each
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5          # (B, T, T)
        wei = F.softmax(wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')), dim=-1)
        return wei @ self.value(x)                                 # (B, T, hs)

class MultiHeadAttention(nn.Module):
    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))  # concatenate explicitly""", language="python")
    if st.button("Compare Build GPT's version with GPT-2's: same weights, count the work, time it", key="mha_btn"):
        from torch.overrides import TorchFunctionMode

        class Calls(TorchFunctionMode):  # counts every torch call, and the matrix multiplications among them
            def __init__(self):
                super().__init__()
                self.mm = self.ops = 0

            def __torch_function__(self, func, types, args=(), kwargs=None):
                self.ops += 1
                self.mm += getattr(func, "__name__", "") in ("linear", "matmul", "__matmul__", "bmm")
                return func(*args, **(kwargs or {}))

        torch.manual_seed(0)
        new = CausalSelfAttention(GPTConfig(block_size=1024)).eval()
        old = copy_heads(new, MultiHeadAttention(GPTConfig(block_size=1024))).eval()
        rows, x8 = [], torch.randn(4, 8, 768)
        with torch.no_grad():
            diff = (new(x8) - old(x8)).abs().max().item()
            for name, m in (("Build GPT", old), ("GPT-2", new)):
                cnt = Calls()
                with cnt:
                    m(x8)
                rows.append({"version": name, "parameters": f"{n_params(m):,}", "matrix multiplications": cnt.mm, "PyTorch calls": cnt.ops,
                             "mask numbers": f"{sum(b.numel() for b in m.buffers()):,}"})
            for T in (64, 1024):  # forward only, 4 sequences, fastest of 5 runs on the CPU
                xx, t = torch.randn(4, T, 768), {}
                for name, m in (("Build GPT", old), ("GPT-2", new)):
                    m(xx)
                    best = float("inf")
                    for _ in range(5):
                        t0 = time.perf_counter(); m(xx); best = min(best, time.perf_counter() - t0)
                    t[name] = 1000 * best
                for r in rows:
                    r[f"CPU ms, T = {T}"] = round(t[r["version"]], 1)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"Build GPT's version against GPT-2's, same weights: largest difference {diff:.1e}. The gain is the work around the arithmetic: fewer calls, one mask. "
                   "It matters most when each call is small (a short context, or a GPU waiting on launches). In Section 2 this (B, 12, T, 64) layout "
                   "lets four lines become one fused call, F.scaled_dot_product_attention (flash attention). · 同一組權重比較；省下的是計算以外的工作。")

    st.subheader("Load OpenAI's weights by name")
    st.caption("按名字載入")
    chapter(1688, "loading the huggingface/GPT-2 parameters")
    GPT2Config, GPT2LMHeadModel = hf_gpt2()
    with torch.device("meta"):
        sd_shapes = GPT2LMHeadModel(GPT2Config()).state_dict()
    blk = st.slider("block", 0, 11, 0, key="blk")
    keys = [k for k in sd_shapes if not k.endswith(".attn.bias") and not k.endswith(".attn.masked_bias")]
    st.dataframe(pd.DataFrame([dict(key=k, hugging_face=tuple(sd_shapes[k].shape), transpose=any(k.endswith(t) for t in TRANSPOSED))
                               for k in keys if not k.startswith("transformer.h.") or k.startswith(f"transformer.h.{blk}.")]), hide_index=True, width="stretch")
    st.caption(f"{len(keys)} named weights; {sum(any(k.endswith(t) for t in TRANSPOSED) for k in keys)} were stored by OpenAI as Conv1D (in, out) "
               "and need .t() for nn.Linear (out, in).")
    w = weights()
    if w:
        hf, ours = w
        prompt = st.text_input("Prompt", "Hello, I'm a language model,", key="prompt_cmp")
        ids = torch.tensor([encoding().encode(prompt)])
        with torch.no_grad():
            diff = (ours(ids)[0] - hf(ids).logits).abs().max().item()
        st.metric("largest logit difference, ours vs Hugging Face", f"{diff:.2e}")
        st.caption("Float32 rounding only: every tensor landed in the right place.")

# ---------------------------------------------------------------------------------------------------- 3 · Sample
with t_sample:
    st.subheader("Top-k sampling")
    st.caption("前 k 取樣")
    chapter(2011, "sampling init, prefix tokens, tokenization")
    shape_box({"model-6"}, "every reshape in this tab · 本頁的每個形狀")
    prompt = st.text_input("Prompt", "Hello, I'm a language model,", key="prompt_s")
    ids = torch.tensor([encoding().encode(prompt)])
    st.dataframe(pd.DataFrame([dict(position=i, id=t, piece=repr(encoding().decode([t]))) for i, t in enumerate(ids[0].tolist())]), hide_index=True)
    w = weights()
    if w:
        ours = w[1]
        k = st.slider("k", 1, 200, 50, key="k")
        with torch.no_grad():
            probs = F.softmax(ours(ids)[0][0, -1].double(), dim=-1)
        top_p, top_i = torch.topk(probs, k)
        st.caption(f"The top {k} hold {top_p.sum():.1%} of the probability; renormalised, the first one goes from {top_p[0]:.1%} to {top_p[0] / top_p.sum():.1%}.")
        st.dataframe(pd.DataFrame([dict(token=repr(encoding().decode([i])), id=i, p=f"{p:.2%}", p_after=f"{p / top_p.sum():.2%}")
                                   for p, i in zip(top_p[:15].tolist(), top_i[:15].tolist())]), hide_index=True)
        chapter(2222, "sampling loop")
        c = st.columns(3)
        n = c[0].number_input("sequences", 1, 5, 5, key="n")
        length = c[1].number_input("total length", ids.shape[1] + 1, 100, max(30, ids.shape[1] + 1), key="len")
        seed = c[2].number_input("seed", 0, 10_000, 42, key="seed")
        if st.button("Generate", key="gen"):
            out = generate_topk(ours, ids.repeat(int(n), 1), max_length=int(length), top_k=k, seed=int(seed))
            for row in out.tolist():
                st.text("> " + encoding().decode(row))
    chapter(2507, "sample, auto-detect the device")
    if st.button("Sample from a random (untrained) model", key="gen_rand"):
        t0 = time.time()
        out = generate_topk(random_display_model(), ids.repeat(2, 1), max_length=ids.shape[1] + 20, top_k=50, seed=42)
        st.caption(f"{time.time() - t0:.2f} s on the CPU")
        for row in out.tolist():
            st.text("> " + encoding().decode(row))

# What each step added, for the "added so far" tables at the end of the Train and Optimization tabs
ADDED = [  # section, step, kind, change, evidence
    (1, "Batches x and y (0:45:50)", "setup", "y is x shifted by one token: 4 × 32 next-token questions per batch", "Train tab"),
    (1, "The loss at the start", "check", "random weights must give about ln 50,257 = 10.82; more means a bad init or a wrong loss", "Train tab"),
    (1, "Overfit one batch (0:56:42)", "check", "the loss on one repeated batch must fall towards 0: proves the model and the optimiser can learn", "Train tab"),
    (1, "AdamW, lr 3e-4", "better", "a step of about lr for every weight, and weight decay kept out of Adam's scaling", "Train tab: the two-weight valley"),
    (1, "DataLoaderLite (1:02:00)", "better", "a fresh batch every step, so a falling loss means learning, not memorising", "Train tab"),
    (1, "Share wte and lm_head (1:06:14)", "better", "one 50,257 × 768 matrix used twice: 38,597,376 fewer parameters (31%)", "Train tab"),
    (1, "Init std 0.02 (1:13:47)", "better", "GPT-2's own initialisation instead of PyTorch's defaults: weights N(0, 0.02), biases 0", "Train tab"),
    (1, "Residual scaling", "better", "weights that add to the residual stream scaled by 1/√(2 × 12), so its spread stays near 1 at depth", "Train tab"),
    (2, "Honest timing and the step log", "check", "synchronise before reading the clock; log loss, dt and tok/s every step with four checks", "this tab: rung 0, steplog"),
    (2, "Rung 1 · TF32", "faster", "float32 matmuls on the Tensor Cores with a 10-bit mantissa: 1,000 → 333 ms in the video", "this tab: rung 1"),
    (2, "Rung 2 · bfloat16 autocast", "faster", "most matmuls in 16 bits, softmax, LayerNorm and the loss kept in float32: 333 → 300 ms", "this tab: rung 2, the trace"),
    (2, "Rung 3 · torch.compile", "faster", "operations fused into fewer kernels, so fewer trips to memory and fewer launches from Python: 300 → 130 ms", "this tab: rung 3, the generated kernel"),
    (2, "Rung 4 · flash attention", "faster", "the (T, T) attention matrix never written to GPU memory: 130 → 96 ms", "this tab: rung 4, FlashAttention 1 and 2"),
    (2, "Rung 5 · vocab 50,304 (a multiple of 2⁷)", "faster", "no ragged last tile in the classifier's matmul: 96 → 93 ms", "this tab: rung 5, study note 27"),
]


def added_so_far(section):
    st.markdown(f"**What we have added so far, Sections 1{' and 2' if section == 2 else ''}** · :small[到目前為止加了甚麼]")
    st.dataframe(pd.DataFrame([dict(section=s, step=n, kind=k, what_it_does=w, where_to_see_it=e) for s, n, k, w, e in ADDED if s <= section]),
                 hide_index=True, width="stretch", key=f"added_{section}")
    st.caption("kind: setup = what training needs before anything else; check = catches a mistake before it costs time; better = the model learns better; faster = the same result in less time. "
               "setup 是訓練的前提；check 在浪費時間之前抓出錯誤；better 令模型學得更好；faster 用更少時間得到同一結果。The ms are the video's, on one A100, B = 16, T = 1,024.")



# ---------------------------------------------------------------------------------------------------- 4 · Train
with t_train:
    training_loop("train")
    st.subheader("Batches: x and y from B·T + 1 tokens")
    st.caption("批次與輸入、目標的配對")
    chapter(2750, "let’s train: data batches (B,T) → logits (B,T,C)")
    shape_box({"train-1", "train-2", "train-3", "train-optim", "train-4", "train-5", "train-7"}, "every reshape in this tab · 本頁的每個形狀")
    if not st.session_state.get("shakes"):
        st.info("The Train tab uses tiny Shakespeare (1.1 MB, from Karpathy's char-rnn repository).")
        if st.button("Get tiny Shakespeare", key="shakes_btn"):
            st.session_state["shakes"] = True
            st.rerun()
    else:
        text = shakespeare()
        tokens = torch.tensor(encoding().encode(text))
        c = st.columns(4)
        c[0].metric("characters", f"{len(text):,}")
        c[1].metric("lines", f"{text.count(chr(10)):,}")
        c[2].metric("GPT-2 tokens", f"{len(tokens):,}")
        c[3].metric("characters per token", f"{len(text) / len(tokens):.2f}")
        c = st.columns(2)
        B = c[0].number_input("B", 1, 8, 4, key="bB")
        T = c[1].number_input("T", 1, 16, 6, key="bT")
        buf = tokens[: B * T + 1]
        l, r = st.columns(2)
        l.caption("x = buf[:-1].view(B, T)")
        l.dataframe(pd.DataFrame(buf[:-1].view(B, T).tolist()), hide_index=True)
        r.caption("y = buf[1:].view(B, T): each target is the next token")
        r.dataframe(pd.DataFrame(buf[1:].view(B, T).tolist()), hide_index=True)

        st.subheader("The loss at the start, then the first training steps")
        st.caption("起始損失與頭幾步")
        chapter(3173, "cross entropy loss")
        st.caption("B and T above control the preview only. Both training runs start from the same random weights with B = 4, T = 32. "
                   "· 上方的 B、T 只控制預覽。兩次訓練都從相同的隨機權重開始，固定用 B = 4、T = 32。")
        st.caption(f"If every token were equally likely, the loss would be −ln(1/50257) = {math.log(50257):.4f}.")
        c = st.columns(2)
        steps = c[0].slider("steps", 1, 50, 20, key="steps")
        if c[1].button(f"Train on {device}: one batch, then fresh batches", key="train_btn"):
            curves, ms = {}, {}
            for name, fresh in [("same batch (overfit)", False), ("fresh batches (DataLoaderLite)", True)]:
                torch.manual_seed(1337)
                model = random_model(device)
                opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
                loader = DataLoaderLite(tokens, 4, 32)
                x, y = loader.next_batch()
                losses, t0 = [], time.time()
                for i in range(steps):
                    if fresh and i:
                        x, y = loader.next_batch()
                    opt.zero_grad()
                    _, loss = model(x.to(device), y.to(device))
                    loss.backward()
                    if not fresh and i == 0:
                        w = model.transformer.h[0].attn.c_attn.weight
                        before, grad = w[0, 0].detach().clone(), w.grad[0, 0].clone()
                    opt.step()
                    if not fresh and i == 0:
                        after = w[0, 0].detach().clone()
                    losses.append(loss.item())  # .item() waits for the device, so the timing is honest
                curves[name], ms[name] = losses, 1000 * (time.time() - t0) / steps
            st.line_chart(pd.DataFrame(curves), height=260)
            st.caption(" · ".join(f"{k}: {v[0]:.2f} → {v[-1]:.2f}, {ms[k]:.0f} ms/step" for k, v in curves.items()) + " (B = 4, T = 32, AdamW lr 3e-4)")
            st.caption(f"First AdamW update · 第一次更新　`h[0].attn.c_attn.weight[0, 0]`　"
                       f"gradient · 梯度 {grad.item():.8f}　weight · 權重 {before.item():.8f} → {after.item():.8f}  \n"
                       "Each loss was computed before its update. · 圖上每個損失值都在該次更新前算出。")
            w = weights() if st.session_state.get("load") else None
            if w:
                x, y = DataLoaderLite(tokens, 4, 32).next_batch()
                with torch.no_grad():
                    st.caption(f"OpenAI's trained GPT-2 on the same first batch: {w[1](x, y)[1].item():.2f}")
        chapter(3720, "data loader lite")
        st.caption(f"One epoch with B = 4, T = 32: ⌊{len(tokens):,} / 128⌋ = {len(tokens) // 128:,} batches.")

    st.subheader("Inside optimizer.step(): SGD, Adam and AdamW")
    st.caption("拆開 optimizer.step()")
    chapter(3402, "optimization loop: overfit a single batch")
    st.caption("Around 57:04 Karpathy swaps SGD for AdamW and treats it as a black box. Here torch.optim's own SGD, Adam and AdamW run 100 steps on a "
               "two-weight valley, L = ½(0.02·(w1 − 3)² + 4·(w2 − 2)²): flat in w1, 200 times steeper in w2, starting at (−2.5, −1). "
               "SGD steps lr × the gradient, so one lr must suit both weights. Adam keeps m (the average gradient) and v (the average squared gradient) "
               "per weight and steps lr·m̂/(√v̂ + ε), about lr for every weight. Adam's weight_decay adds wd·w to the gradient, so √v̂ divides the decay too; "
               "AdamW subtracts lr·wd·w on its own first. With wd 0 the two are the same. "
               "約 57:04 Karpathy 改用 AdamW 並當作黑盒子。這裡用 torch.optim 本身的 SGD、Adam、AdamW 在兩個權重的山谷上跑 100 步："
               "SGD 每步走 lr × 梯度；Adam 每個權重保留 m 和 v，每步約走 lr；Adam 的 weight_decay 加進梯度，被 √v̂ 一起除；AdamW 先單獨減去 lr·wd·w。")
    c = st.columns(4)
    lr_sgd = c[0].slider("SGD lr", 0.05, 0.6, 0.4, 0.05, key="opt_lr_sgd")
    lr_adam = c[1].slider("Adam, AdamW lr", 0.02, 0.5, 0.1, 0.02, key="opt_lr_adam")
    wd = c[2].slider("weight decay wd", 0.0, 1.0, 0.1, 0.01, key="opt_wd")
    beta2 = c[3].select_slider("β2 (0.999 default · 0.95 GPT-3)", [0.95, 0.999], 0.999, key="opt_b2")
    runs = valley_runs(lr_sgd, lr_adam, wd, beta2)
    t = st.slider("step t", 1, VALLEY["steps"], VALLEY["steps"], key="opt_t")
    pic = st.empty()
    if st.button("▶ Play the steps · 播放", key="opt_play"):
        for k in range(1, VALLEY["steps"] + 1):
            pic.altair_chart(valley_chart(runs, k, wd), width="stretch")
            time.sleep(0.04)
    else:
        pic.altair_chart(valley_chart(runs, t, wd), width="stretch")
    vec = lambda a: "(" + ", ".join(f"{x:.3g}" for x in a) + ")" if a else "none"  # noqa: E731
    st.dataframe(pd.DataFrame([{"optimizer": k, "w before": vec(r[t - 1]["w"]), "g = ∇L": vec(r[t - 1]["g"]), "m (exp_avg)": vec(r[t - 1]["m"]),
                                "v (exp_avg_sq)": vec(r[t - 1]["v"]), "Δw": vec([b - a for a, b in zip(r[t - 1]["w"], r[t - 1]["w1"])]),
                                "w after": vec(r[t - 1]["w1"])} for k, r in runs.items()]), hide_index=True)
    st.caption(f"Step {t}. m and v are read from optimizer.state, as AdamW keeps them for every weight of the 124M model too: "
               f"2 × {n_params(random_display_model()):,} × 4 bytes ≈ 1 GB in float32. Gray ×: the minimum (3, 2); with wd, the other gray mark is where L + ½·wd·|w|² is lowest, "
               "where SGD and Adam head. 灰色標記：最低點，以及（有 wd 時）SGD 和 Adam 走向的 L2 最低點。")

    st.subheader("wte and lm_head: one tensor")
    st.caption("權重共用")
    chapter(3974, "parameter sharing wte and lm_head")
    rm = random_display_model()
    untied = n_params(rm) + rm.lm_head.weight.numel()
    st.caption(f"Our model: same tensor = {rm.transformer.wte.weight.data_ptr() == rm.lm_head.weight.data_ptr()}; "
               f"{n_params(rm):,} parameters tied against {untied:,} untied, saving {untied - n_params(rm):,} ({(untied - n_params(rm)) / n_params(rm):.1%}). "
               "The classifier's multiplication still happens, so tying saves memory, not arithmetic.")
    w = weights() if st.session_state.get("load") else None
    if w:
        sd = w[0].state_dict()
        st.caption(f"OpenAI's checkpoint: wte equals lm_head element for element = {torch.equal(sd['transformer.wte.weight'], sd['lm_head.weight'])}.")

    st.subheader("Initialisation: std 0.02, and 1/√(2·n_layer) on the residual layers")
    st.caption("初始化")
    chapter(4427, "model initialization: std 0.02, residual init")
    h0 = rm.transformer.h[0]
    st.dataframe(pd.DataFrame([dict(tensor=n, measured_std=f"{t.std():.5f}", intended=f"{s:.5f}") for n, t, s in [
        ("wte", rm.transformer.wte.weight, 0.02), ("h.0.attn.c_attn", h0.attn.c_attn.weight, 0.02),
        ("h.0.attn.c_proj", h0.attn.c_proj.weight, 0.02 * 24 ** -0.5), ("h.0.mlp.c_proj", h0.mlp.c_proj.weight, 0.02 * 24 ** -0.5)]]), hide_index=True)
    n_add = st.slider("additions to a 768-wide stream", 1, 400, 100, key="n_add")
    gen = torch.Generator().manual_seed(42)
    plain, scaled = torch.zeros(768), torch.zeros(768)
    for _ in range(n_add):
        r = torch.randn(768, generator=gen)
        plain += r
        scaled += n_add ** -0.5 * r
    st.caption(f"After {n_add} additions of N(0, 1): std {plain.std():.2f} (√n = {n_add ** 0.5:.2f}); "
               f"with each scaled by n^−0.5 first: {scaled.std():.2f}. GPT-2 has n = 2 × 12 = 24.")
    added_so_far(1)

# ---------------------------------------------------------------------------------------------------- 5 · Optimization (Section 2)
def tf32(t):
    """float32 with its mantissa rounded to TF32's 10 bits (round to nearest even), as the A100's Tensor Cores do inside a matmul."""
    i = t.contiguous().view(torch.int32).to(torch.int64)
    i = (i + 0xFFF + ((i >> 13) & 1)) & ~0x1FFF
    return ((i + 2**31) % 2**32 - 2**31).to(torch.int32).view(torch.float32)


def sync(d):
    if d == "cuda":
        torch.cuda.synchronize()
    elif d == "mps":
        torch.mps.synchronize()


def median_ms(fn, d, reps=7):
    fn(); sync(d)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); sync(d); ts.append(1000 * (time.perf_counter() - t0))
    return sorted(ts)[reps // 2]


AC_PARTS = {"embedding": "wte, wpe lookups", "add": "residual adds", "native_layer_norm": "LayerNorm", "addmm": "Linear (with bias)", "mm": "Linear (lm_head, no bias)",
            "linear": "Linear (mps runs it as one op)", "bmm": "attention q@kᵀ and att@v", "_softmax": "attention softmax", "gelu": "GELU",
            "_log_softmax": "loss, part 1: log_softmax", "nll_loss_forward": "loss, part 2: nll_loss", "mul": "attention scale × 1/√hs",
            "masked_fill": "attention mask", "_to_copy": "casts autocast inserted"}


def autocast_trace(dv, dt):
    """The precision each of GPT-2's operations runs in under autocast on this device: a 2-block model (the other 10 repeat them), forward and loss."""
    from torch.utils._python_dispatch import TorchDispatchMode

    seen = {}

    class Trace(TorchDispatchMode):  # sees each operation after autocast has chosen its precision
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            r = func(*args, **(kwargs or {}))
            t = next((t for t in (r if isinstance(r, (tuple, list)) else [r]) if torch.is_tensor(t) and t.is_floating_point()), None)
            if func.overloadpacket.__name__ in AC_PARTS and t is not None:
                seen.setdefault(AC_PARTS[func.overloadpacket.__name__], set()).add(str(t.dtype).replace("torch.", ""))
            return r
    torch.manual_seed(0)
    m = GPT(GPTConfig(n_layer=2)).to(dv)
    idx = torch.randint(0, 50257, (2, 64), device=dv)
    try:
        with Trace(), torch.autocast(device_type=dv, dtype=dt):
            logits, _ = m(idx, idx.roll(-1, 1))
    except Exception as e:  # e.g. autocast on mps with PyTorch 2.1.2
        return [dict(operation=f"autocast on {dv}: {type(e).__name__}: {str(e).splitlines()[0][:100]}", runs_in="—")]
    rows = [dict(operation=v, runs_in=" + ".join(sorted(seen[v]))) for v in AC_PARTS.values() if v in seen]
    if logits.dtype != dt:  # autocast ran but did not use this type
        rows.insert(0, dict(operation=f"autocast did not use {dt} here (PyTorch {torch.__version__}): the logits are {logits.dtype}", runs_in="—"))
    return rows + [dict(operation="weights", runs_in=str(m.lm_head.weight.dtype).replace("torch.", ""))]


def gelu_by_hand(x):
    """GPT-2's tanh GELU written out: each step is its own PyTorch operation, so its own kernel and its own trip to memory."""
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def bytes_moved(fn, *args):
    """Run fn eagerly and add up, for every operation, the bytes it reads (its tensor inputs) and writes (its outputs):
    what each separate kernel moves between memory and the chip. Returns (operations, bytes)."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Count(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = self.bytes = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            r = func(*args, **(kwargs or {}))
            ts = [a for a in args if torch.is_tensor(a)] + [t for t in (r if isinstance(r, (tuple, list)) else [r]) if torch.is_tensor(t)]
            self.ops += 1
            self.bytes += sum(t.numel() * t.element_size() for t in ts)
            return r
    with Count() as c:
        fn(*args)
    return c.ops, c.bytes


@st.cache_data(show_spinner="compiling GELU with torch.compile (the first time takes about 10 s)")
def compiled_gelu():
    """Compile gelu_by_hand for the CPU. Returns the kernel Inductor generated (its #include line, a local path, dropped) and timings."""
    from torch._inductor.utils import run_and_get_code
    torch._dynamo.reset()
    x = torch.randn(4 * 1024, 3072)
    f = torch.compile(gelu_by_hand)
    _, sources = run_and_get_code(f, x)
    src = sources[0]
    i = src.find("'''", src.find("async_compile.cpp")) + 3  # the kernel is the string passed to async_compile.cpp(...) (cpp_pybinding in newer torch)
    kernel = "\n".join(line for line in src[i:src.find("'''", i)].strip("\n").split("\n") if not line.startswith("#include"))
    ms = {"by hand: 8 operations": median_ms(lambda: gelu_by_hand(x), "cpu"), "torch.compile: 1 fused kernel": median_ms(lambda: f(x), "cpu"),
          "F.gelu: PyTorch's own kernel": median_ms(lambda: F.gelu(x, approximate="tanh"), "cpu")}
    return kernel, ms, bytes_moved(gelu_by_hand, x), x.numel() * x.element_size()


with t_speed:
    st.subheader("Section 2 · Optimization: the same model and the same loss, about 11× faster")
    st.caption("第二節 · 優化，同一模型、同一損失，快約 11 倍")
    chapter(4938, "SECTION 2: Let’s make it fast. GPUs, mixed precision, 1000ms")
    training_loop("speed")
    shape_box({"speed-2", "speed-5", "speed-6"}, "every reshape in Section 2 · 第二節的每個形狀")
    st.markdown("""
**The ladder.** Each rung keeps every change before it. None changes what the model computes, only how the GPU computes it: the loss stays about the
same while one training step gets faster. The times are the video's, on one A100 (B = 16, T = 1,024). Colab's `colab/section2.ipynb` runs the same
ladder on a real NVIDIA GPU; the buttons below measure the mechanism behind each rung on this machine.
:small[**階梯**：每一級保留之前的所有改動。沒有一級改變模型算的東西，只改變 GPU 怎樣算：損失幾乎不變，每步變快。時間取自影片（一張 A100）。]

| rung | change in the code | what it removes | ms per step |
|---|---|---|---|
| 0 | float32, four-line attention, every operation its own kernel | (the starting point) | 1,000 |
| 1 | `torch.set_float32_matmul_precision("high")` | slow float32 arithmetic: matmuls move to the Tensor Cores (TF32) | 333 |
| 2 | `with torch.autocast(device_type, dtype=torch.bfloat16):` | half the bytes for most matmuls and their outputs | 300 |
| 3 | `model = torch.compile(model)` | trips to GPU memory between operations, and most of the kernel launches from Python | 130 |
| 4 | `F.scaled_dot_product_attention(q, k, v, is_causal=True)` | the (T, T) attention matrix in GPU memory | 96 |
| 5 | `GPTConfig(vocab_size=50304)` | a ragged last tile: 50,304 = 2⁷ × 3 × 131 | 93 |

"Manual → fused": rung 0 runs every operation as its own kernel: attention's four lines, and around the model's single `nn.GELU` call the residual
adds, the LayerNorms, the loss and all their backward steps. Rung 3 hands those chains to a compiler, which fuses them; rung 4 replaces attention's four
lines with one library call. The GELU written out step by step in rung 3 is the example that shows what fusion saves; the model itself calls one GELU.
:small[「手寫 → 融合」：第 0 級每個運算各自一個 kernel：注意力的四行，以及模型那一個 nn.GELU 呼叫前後的殘差加法、LayerNorm、損失和它們所有的反向步驟。]
:small[第 3 級把這些運算鏈交給編譯器融合；第 4 級用一個函式庫呼叫取代注意力的四行。第 3 級逐步寫出的 GELU 是說明融合省了甚麼的例子；模型本身只呼叫一個 GELU。]
""")

    # the ladder as colab/section2.ipynb printed it on Colab's free T4, 2026-12-15: rung, ms per step (median of the steps not compiling),
    # tokens per second, loss at step 0 and step 11, peak GB above what was held before the rung
    T4 = [("0 · float32", 1122, 3651, 10.929, 7.353, 9.7), ("1 · + TF32", 1143, 3584, 10.929, 7.353, 9.7), ("2 · + autocast", 463, 8846, 10.929, 7.353, 9.3),
          ("3 · + torch.compile", 308, 13313, 10.929, 7.353, 6.9), ("4 · + flash attention", 261, 15684, 10.929, 7.353, 4.5), ("5 · + vocab 50,304", 244, 16803, 10.929, 7.389, 4.4)]
    assert all(abs(4 * 1024 / ms * 1000 - tok) / tok < 0.003 for _, ms, tok, *_ in T4), "a T4 row's ms and tokens per second disagree (B = 4, T = 1,024)"
    x = lambda i: f"{T4[i - 1][1] / T4[i][1]:.2f}"  # noqa: E731  a rung's time against the rung before
    st.markdown("**The same ladder on a real GPU: Colab's free T4** · :small[同一條階梯在真正的 GPU 上：Colab 免費的 T4]")
    st.dataframe(pd.DataFrame([dict(rung=r, ms_per_step=f"{ms:,}", against_rung_before="—" if i == 0 else f"× {x(i)}", tokens_per_s=f"{tok:,}",
                                    loss=f"{l0:.3f} → {l11:.3f}", peak_GB=gb) for i, (r, ms, tok, l0, l11, gb) in enumerate(T4)]), hide_index=True)
    st.markdown(f"""
`colab/section2.ipynb` on an NVIDIA T4 (compute capability 7.5, 16 GB, PyTorch 2.14.1+cu130), 2026-12-15. Every rung trains 12 steps from the same random
weights on the same batches, B = 4, T = 1,024; ms is the median of the steps not spent compiling, peak GB only what the rung itself allocated.
All six rungs: {T4[0][1]:,} → {T4[-1][1]} ms, {T4[0][1] / T4[-1][1]:.1f}× faster (the video's A100: 1,000 → 93 ms, 10.8×, with four times the batch).

- **Rung 1 does nothing here** (× {x(1)}): a T4's Tensor Cores take float16 but neither TF32 nor bfloat16, so float32 matmuls stay on the ordinary float32 units.
- **Rung 2 is the T4's big jump** (× {x(2)}): float16 is the first format its Tensor Cores take, so autocast does what TF32 and bfloat16 did between them on the A100.
  float16 overflows where bfloat16 would not, hence the gradient scaler in rung 2's code.
- **Rung 3** (× {x(3)}) also cuts peak memory, {T4[2][5]} → {T4[3][5]} GB: a fused kernel keeps a chain's in-between results in registers, and the compiled backward
  pass recomputes some of them instead of storing them (how much each saves was not measured). Compiling costs once: rung 4's first step took 31 s.
- **Rung 4** (× {x(4)}), {T4[3][5]} → {T4[4][5]} GB: no layer stores its T × T attention matrix. PyTorch's FlashAttention kernel needs an A100 or newer, so on a T4
  its rules fall back to the memory-efficient kernel (which one ran was not logged). One layer alone (notebook cell 8, float16): the four lines 4.94 ms and 208 MB
  above the inputs, the fused call 0.54 ms and 6 MB, 9.1× faster; outputs within 0.002, float16's rounding.
- **Rung 5** (× {x(5)}) changes the last loss, {T4[5][4]} against {T4[4][4]}: the larger embedding table takes more numbers from the random generator, so every
  weight created after it starts differently (checked on a Mac: same seed, block 0's weights differ between the two vocabularies and match for the same one).
  Rungs 0 to 4 end at the same loss to three decimals: those changes altered how fast the model computes, not what it computes.
- **Before the ladder** (cells 4 and 5): one step from random weights passed all 7 checks (loss 10.929 → 9.423 on the same batch, gradient norm 31.12), then
  50 steps under autocast took the loss from 10.9285 to 6.0587 at 463 to 478 ms a step. Rung 3's GELU by hand compiled on the T4 to one Triton kernel,
  `triton_poi_fused_add_mul_pow_tanh_0`: one load, one store, every operation in between in registers.

:small[T4 上六級合共快 {T4[0][1] / T4[-1][1]:.1f} 倍（影片的 A100：10.8 倍）。T4 沒有 TF32 和 bfloat16，所以最大的一跳在第 2 級（float16 autocast，要配梯度縮放器）；]
:small[compile 和 flash attention 也把記憶體峰值由 {T4[2][5]} 降到 {T4[4][5]} GB；第 0 到 4 級的最後損失相同，第 5 級因為嵌入表變大、隨機起點不同而略有分別。]
""")

    # ---- rung 0
    st.markdown("### Rung 0 · Measure first: float32, and honest timing")
    st.caption("先量度：float32 與誠實的計時")
    st.code('''# Rung 0 (1:22:18): float32 everywhere, attention as four separate operations. Time one training step.
model = GPT(GPTConfig()).to("cuda")
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
for step in range(50):
    t0 = time.time()
    x, y = train_loader.next_batch()
    x, y = x.to("cuda"), y.to("cuda")
    optimizer.zero_grad()
    logits, loss = model(x, y)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()          # the CPU only queues GPU kernels: wait for them, or dt measures the queueing
    dt = time.time() - t0
    tokens_per_sec = (train_loader.B * train_loader.T) / dt   # the number to compare across rungs and machines
    print(f"step {step}, loss {loss.item():.4f}, dt {1000 * dt:.0f} ms, tok/s {tokens_per_sec:.0f}")''', language="python")
    st.caption("The A100 times are the video's (one GPU, B = 16, T = 1,024). A Mac has no Tensor Cores, so TF32 is emulated, and with PyTorch 2.1.2 autocast and "
               "torch.compile do not run on mps. A100 的時間取自影片；Mac 沒有 Tensor Core。")

    st.markdown("**NVIDIA A100 against Apple M2 Max: the official figures** · :small[官方規格對比]")
    st.dataframe(pd.DataFrame([
        dict(item="matrix units", nvidia_a100_80gb_sxm="Tensor Cores (TF32, bfloat16, float16)", apple_m2_max="none in the M2's GPU (the M5, Oct 2025, adds a Neural Accelerator per GPU core)"),
        dict(item="float64 (FP64)", nvidia_a100_80gb_sxm="9.7 TFLOPS (19.5 on FP64 Tensor Cores)", apple_m2_max="not on the GPU: Metal has no 64-bit float (the CPU can)"),
        dict(item="float32", nvidia_a100_80gb_sxm="19.5 TFLOPS", apple_m2_max="not published by Apple"),
        dict(item="TF32", nvidia_a100_80gb_sxm="156 TFLOPS", apple_m2_max="no such format"),
        dict(item="bfloat16 / float16", nvidia_a100_80gb_sxm="312 TFLOPS", apple_m2_max="not published; no Tensor Cores"),
        dict(item="memory", nvidia_a100_80gb_sxm="80 GB HBM2e, the GPU's own", apple_m2_max="up to 96 GB unified, shared by CPU and GPU"),
        dict(item="memory bandwidth", nvidia_a100_80gb_sxm="2,039 GB/s", apple_m2_max="400 GB/s"),
        dict(item="other", nvidia_a100_80gb_sxm="up to 400 W", apple_m2_max="16-core Neural Engine, 15.8 trillion ops/s (PyTorch's mps does not use it)")]), hide_index=True)
    st.caption("Sources, read 2026-11-29: [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/) (A100 80GB SXM column) · "
               "[Apple, M2 Pro and M2 Max](https://www.apple.com/newsroom/2023/01/apple-unveils-m2-pro-and-m2-max-next-generation-chips-for-next-level-workflows/) · "
               "[Apple, M5](https://www.apple.com/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-performance-for-apple-silicon/)")
    d = st.session_state.get("device", "cpu")
    c = st.columns(2)
    if c[0].button(f"Measure this machine: matmul TFLOPS and bandwidth on {d}", key="sp_spec"):
        rows = []
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            try:
                a = torch.randn(2048, 2048, device=d, dtype=dt)
                rows.append(dict(dtype=str(dt).replace("torch.", ""), result=f"{2 * 2048**3 / (median_ms(lambda: a @ a, d) / 1000) / 1e12:.2f} TFLOPS"))
            except Exception as e:  # e.g. bfloat16 on mps with PyTorch 2.1.2
                rows.append(dict(dtype=str(dt).replace("torch.", ""), result=f"{type(e).__name__}: {str(e).splitlines()[0][:80]}"))
        xb_ = torch.empty(2**26, device=d)
        rows.append(dict(dtype="copy, 256 MB", result=f"{2 * xb_.numel() * 4 / (median_ms(lambda: xb_.clone(), d) / 1000) / 1e9:.0f} GB/s"))
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Measured now on this machine. On the study page's M2 Max: 10.6 TFLOPS float32, 10.9 float16, bfloat16 not supported on mps, 297 GB/s.")
    if c[1].button(f"Honest timing on {d}", key="sp_sync"):
        a = torch.randn(2048, 2048, device=d); a @ a; sync(d)
        t0 = time.perf_counter(); b = a @ a; t1 = time.perf_counter(); sync(d); t2 = time.perf_counter()
        st.caption(f"{d}: a 2,048 × 2,048 matmul returned after {1000 * (t1 - t0):.2f} ms and finished after {1000 * (t2 - t0):.2f} ms. "
                   "On a GPU the first number is only the queueing; time with a synchronise.")

    st.markdown("**Watch every step: loss, dt, tokens/s** · :small[每一步的檢查] (study note 26)")
    st.caption("steplog.py writes one line per step and checks it: init (step 0's loss far from ln 50,257 = 10.82), nonfinite (NaN or inf: the run stops), "
               "warmup (the first step, left out of the median) and slow (more than 2 × the median of the earlier steps). "
               "每步一行，並檢查起始損失、NaN、熱身步和慢步。")
    st.code('''log = StepLog("run.jsonl", tokens_per_step=B * T, device=device)   # one JSON line per step, plus the checks
for step in range(max_steps):
    log.start()                    # synchronises, then starts the clock
    ...                            # the training step
    log.end(step, loss)            # synchronises, stops the clock, writes loss, dt_ms, tok_s and any flags''', language="python")
    if st.button(f"Train 10 logged steps on {d}: B = 4, T = 128, tiny Shakespeare", key="sp_log"):
        import tempfile
        loader = DataLoaderLite(torch.tensor(encoding().encode(shakespeare())), 4, 128)
        torch.manual_seed(1337)
        m = GPT(GPTConfig()).to(d)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
        log, rows = StepLog(str(pathlib.Path(tempfile.mkdtemp()) / "steplog.jsonl"), tokens_per_step=4 * 128, device=d), []
        try:
            for step in range(10):
                log.start()
                x, y = loader.next_batch()
                opt.zero_grad()
                _, loss = m(x.to(d), y.to(d))
                loss.backward()
                opt.step()
                rows.append(log.end(step, loss))
        except FloatingPointError as e:  # a NaN or infinite loss: show what was logged before it
            st.error(str(e))
        df = pd.DataFrame(rows).assign(flags=lambda f: f["flags"].apply(", ".join)) if rows else pd.DataFrame()
        st.dataframe(df, hide_index=True, key="log_table")
        for col, name in zip(st.columns(3), ("loss", "dt_ms", "tok_s")) if rows else ():
            col.caption(name); col.line_chart(df.set_index("step")[[name]], height=160)

    # ---- rung 1
    st.markdown("### Rung 1 · TF32: the same float32 code on the Tensor Cores · TF32")
    chapter(5294, "Tensor Cores, timing the code, TF32 precision, 333ms")
    st.code('''# Rung 1: one line, once, before training. Every float32 matmul may now use the Tensor Cores: inside the multiply the inputs
# keep 10 of their 23 mantissa bits (TF32); the inputs, the outputs and the sums stay float32. Needs an NVIDIA Ampere GPU or newer.
torch.set_float32_matmul_precision("high")      # "highest" = full float32 (the default); "high" = TF32 allowed''', language="python")
    st.markdown("**A number in four formats** · :small[一個數的四種格式]")
    xv = st.number_input("a number", value=0.1, format="%.10g", key="fmt_x")
    x32 = torch.tensor([xv], dtype=torch.float32)
    st.dataframe(pd.DataFrame([dict(format=n, value_kept=f"{v:.10g}", exponent_bits=e, mantissa_bits=m, gap_after_1=f"{g:.3g}", largest=f"{mx:.3g}") for n, v, e, m, g, mx in [
        ("float64 (CPU only on a Mac)", torch.tensor([xv], dtype=torch.float64).item(), 11, 52, torch.finfo(torch.float64).eps, torch.finfo(torch.float64).max),
        ("float32", x32.item(), 8, 23, torch.finfo(torch.float32).eps, torch.finfo(torch.float32).max),
        ("TF32 (emulated)", tf32(x32).item(), 8, 10, 2 ** -10, torch.finfo(torch.float32).max),
        ("bfloat16", x32.to(torch.bfloat16).item(), 8, 7, torch.finfo(torch.bfloat16).eps, torch.finfo(torch.bfloat16).max),
        ("float16", x32.to(torch.float16).item(), 5, 10, torch.finfo(torch.float16).eps, torch.finfo(torch.float16).max)]]), hide_index=True, key="fmt_table")
    st.caption("Try 70000: float16 overflows to inf (its largest number is 65,504), bfloat16 keeps it coarsely. Try 1e-8: float16 rounds it to 0, which is why float16 training needs a gradient scaler.")

    # ---- rung 2
    st.markdown("### Rung 2 · bfloat16 autocast: 16 bits where it is safe · bfloat16 autocast")
    chapter(5978, "float16, gradient scalers, bfloat16, 300ms")
    st.code('''torch.set_float32_matmul_precision("high")       # 1. once, at the top: float32 matmuls may use TF32 (NVIDIA Ampere and newer)
model = GPT(GPTConfig()).to(device)              # 2. the weights stay float32: no model.half() or model.bfloat16()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
scaler = torch.amp.GradScaler(device_type, enabled=(dtype == torch.float16))   # 3. float16 only; otherwise it does nothing
for step in range(max_steps):
    optimizer.zero_grad()
    with torch.autocast(device_type=device_type, dtype=dtype, enabled=(dtype != torch.float32)):   # 4. the forward pass and the loss
        logits, loss = model(x, y)
    scaler.scale(loss).backward()                # 5. outside autocast
    scaler.unscale_(optimizer)                   # 6. back to real gradient sizes before clipping
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)                       # 7. skips the step if a gradient overflowed
    scaler.update()''', language="python")
    st.caption("This is the study page's code, run there on an M2 Max with PyTorch 2.11 in four setups. `torch.amp.GradScaler` needs a newer PyTorch than 2.1.2, which has only `torch.cuda.amp.GradScaler`.")
    st.markdown("**Autocast, operation by operation** · :small[autocast 逐個運算看] (study note 25)")
    st.caption("Karpathy says he does not know exactly which operations autocast keeps in float32. This traces our model's forward pass and loss and shows "
               "the precision each operation ran in. The CPU's and the Apple GPU's answers differ; see study note 25. "
               "追蹤模型前向傳播和損失裡每個運算實際用的精度。")
    ac_dt = st.radio("autocast type", ["bfloat16", "float16"], horizontal=True, key="ac_dt")
    if st.button(f"Trace autocast on {d} in {ac_dt}", key="sp_trace"):
        st.dataframe(pd.DataFrame(autocast_trace(d, getattr(torch, ac_dt))), hide_index=True, key="ac_table")

    # ---- rung 3
    st.markdown("### Rung 3 · torch.compile, and where the time really goes: the GPU's memory")
    st.caption("torch.compile 與 GPU 的記憶體")
    chapter(6495, "torch.compile, Python overhead, kernel fusion, 130ms")
    st.markdown("""
**The memory ladder of a GPU.** A GPU computes in its streaming multiprocessors. Each has a small amount of very fast
memory on the chip: registers, and SRAM (shared memory / L1) that its threads share. Further away are a larger L2 cache and then HBM, the
GPU's main memory (80 GB on the A100 80GB, read at 2,039 GB/s; table above). HBM is large and fast by any other standard, but the arithmetic
units are faster still: at 312 TFLOPS of bfloat16 and 2,039 GB/s, a kernel must do about 153 operations for every byte it brings from HBM
(about 306 for each 2-byte bfloat16 number), or the arithmetic units wait.
:small[GPU 的記憶體階梯：運算在 streaming multiprocessor 進行，每個有晶片上很快但很小的暫存器和 SRAM；外面是較大的 L2，再外面是 HBM（A100 80GB：80 GB、每秒 2,039 GB）。]
:small[算術單元比 HBM 快得多：每從 HBM 取一個 byte，要做約 153 次運算（一個 2 byte 的 bfloat16 數約 306 次），算術單元才不會閒着。]

**Two kinds of operations.** A matmul reuses every number it loads many times (once for every output column it contributes to), so it can keep the
arithmetic units busy: *compute-bound*. GELU, adding, scaling and masking use each number once or twice: *memory-bound*, their time is the time
to move the numbers. In eager PyTorch every operation is a separate kernel: it reads its inputs from HBM and writes its result back to HBM,
and Python decides, one operation at a time, which kernel to launch next.
:small[兩種運算：矩陣乘法每個數重用很多次，受算力限制；GELU、加法、縮放、遮罩每個數只用一兩次，受記憶體限制，時間花在搬數。eager PyTorch 每個運算是一個 kernel，各自從 HBM 讀、寫回 HBM。]

**What `torch.compile` does.** TorchDynamo reads the Python of `forward` once and records the whole graph of operations; TorchInductor then
writes new kernels (Triton on an NVIDIA GPU, C++ on a CPU) in which chains of memory-bound operations are *fused*: each number is loaded once,
every step is done in registers, and only the result is stored. Python still launches the kernels, but once per fused kernel instead of once per
operation. The first step pays for compiling.
:small[torch.compile：TorchDynamo 把 forward 的整個運算圖記錄下來；TorchInductor 再寫出新的 kernel，把一串受記憶體限制的運算融合：每個數只載入一次，在暫存器裡做完，只寫回結果。]
""")
    st.code('''# Rung 3: one line after building the model. The first steps compile (slow); the later ones run fused kernels.
model = GPT(GPTConfig()).to(device)
model = torch.compile(model)       # same model, same weights, same loss: only the kernels change''', language="python")
    st.caption("A100 ratio: 312e12 / 2,039e9 ≈ 153 operations per byte loaded, 306 per bfloat16 number, from the specs table above (bfloat16 Tensor Core peak; real kernels reach less).")
    if st.button("See what torch.compile writes for GELU, and time it (CPU)", key="sp_compile"):
        kernel, ms, (n_ops, moved), size = compiled_gelu()
        st.markdown(f"GELU by hand on a (4,096, 3,072) float32 tensor ({size / 1e6:.1f} MB): **{n_ops} separate operations moving {moved / 1e6:.0f} MB** in and out of "
                    f"memory, measured operation by operation. Fused, the same GELU reads the tensor once and writes the result once: **{2 * size / 1e6:.0f} MB**, "
                    f"{moved / (2 * size):.0f}× less. The kernel Inductor generated: one loop, one load (`in_ptr0`), every step in temporaries (registers), one store (`out_ptr0`).")
        st.code(kernel, language="cpp")
        st.dataframe(pd.DataFrame([dict(version=k, ms=round(v, 2)) for k, v in ms.items()]), hide_index=True, key="compile_table")
        st.caption("On this CPU the gain is small: its caches hold part of the tensor between operations, and an elementwise loop is cheap. On a GPU, "
                   "where each eager operation goes back to HBM, fusion and fewer kernel launches give the 300 → 130 ms of the video. 在 CPU 上收益小：快取保留了部分數據；在 GPU 上每個 eager 運算都回到 HBM。")

    # ---- rung 4
    st.markdown("### Rung 4 · Flash attention: fusion that a compiler cannot find · Flash attention")
    chapter(7218, "flash attention, 96ms")
    st.code('''# Rung 4: inside CausalSelfAttention.forward, replace the four lines
#   att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))    # scores: (B, nh, T, T) written to HBM
#   att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))  # read and written again
#   att = F.softmax(att, dim=-1)                                         # again
#   y = att @ v                                                          # read once more
# with one call. It computes the same numbers block by block in SRAM, never storing the (T, T) matrix.
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)''', language="python")
    st.markdown("""
**Why a compiler cannot fuse attention by itself.** Softmax divides by the sum of a whole row, and subtracts the row's maximum first so `exp` does not
overflow: no output is final until the whole row has been seen. FlashAttention computes it anyway in one pass with the **online softmax**: it walks
along the row in blocks, keeping a running maximum `m` and a running sum `l`; when a block brings a larger maximum, everything summed so far is
multiplied by `exp(m_old − m_new)`. The answer is exact, not an approximation. Forward, it does about the same arithmetic as the four lines (less
with the causal skip) and moves far fewer bytes; the extra arithmetic is in the backward pass, which recomputes the blocks instead of storing the T × T matrix.
:small[為甚麼編譯器自己融合不了注意力：softmax 要整行的最大值和總和，輸出才確定。FlashAttention 用 online softmax 一次走完：逐塊前進，保留目前的最大值 m 和總和 l；新塊帶來更大的最大值時，]
:small[之前的總和乘以 exp(m_old − m_new)。結果是精確的。前向的算術量與四行差不多（因果跳過的塊更少），但搬的數據少很多；多出的算術在反向：它重算各塊，而不是儲存 T × T 矩陣。]

**FlashAttention 1 (2022) and 2 (2023), written out.** `flash_attention.py` writes both algorithms as plain PyTorch loops, from the papers' Algorithm 1,
with a counter of every number moved to or from "HBM" (each tensor outside the loops). The differences:

| | FlashAttention 1 | FlashAttention 2 |
|---|---|---|
| outer loop | blocks of K and V | blocks of Q |
| a Q block's running O, l, m | read from HBM and written back on every visit | stay on the chip; O written once |
| normalising O | divided by l after every block | kept unnormalised, divided once at the end |
| saved for the backward pass | m and l | only the logsumexp L = m + log l |
| on a GPU | parallel over batch and heads | also over Q blocks, so long sequences fill the chip |

FlashAttention 2 also splits the work inside a block differently between warps (Q split instead of K), which plain PyTorch cannot show.
The backward pass recomputes the attention block by block from Q, K, V and L instead of storing it. :small[兩版的分別見上表；FlashAttention 2 也改變了 warp 之間的分工，純 PyTorch 表達不到。]
""")
    st.code(inspect.getsource(fa.flash1), language="python")
    st.code(inspect.getsource(fa.flash2), language="python")
    c = st.columns(2)
    if c[0].button("Run FlashAttention 1 and 2 against the four lines: T = 1,024, one head of 64, CPU", key="sp_fa"):
        torch.manual_seed(0)
        q, k, v = (torch.randn(1024, 64, dtype=torch.float64) for _ in range(3))
        rows, m0 = [], fa.Mem()
        t0 = time.perf_counter(); ref = fa.naive(q, k, v, True, m0); t_ref = time.perf_counter() - t0
        rows.append(dict(method="four lines, one kernel each", read=f"{m0.read:,}", written=f"{m0.written:,}", O_divisions="—", max_difference="—", ms=round(1000 * t_ref, 1)))
        for name, fn in (("FlashAttention 1", fa.flash1), ("FlashAttention 2", fa.flash2)):
            mem = fa.Mem()
            t0 = time.perf_counter(); out, _, stats = fn(q, k, v, True, 64, 64, mem); t = time.perf_counter() - t0
            rows.append(dict(method=name, read=f"{mem.read:,}", written=f"{mem.written:,}", O_divisions=str(stats["o_divides"]),
                             max_difference=f"{(out - ref).abs().max().item():.1e}", ms=round(1000 * t, 1)))
        st.dataframe(pd.DataFrame(rows), hide_index=True, key="fa_table")
        st.caption("Numbers counted, not bytes: float64 here so the comparison is exact. The loops are slow in Python; the counts are what a single CUDA kernel saves. "
                   "數的是「數字」的個數；Python 迴圈本身慢，計數才是 CUDA kernel 省下的東西。")
    if c[1].button(f"Attention: four lines against one call on {d}", key="sp_flash"):
        q, k, v = (torch.randn(4, 12, 1024, 64, device=d) for _ in range(3))
        mask = torch.tril(torch.ones(1024, 1024, device=d)).bool()

        def four_lines():
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(64))
            att = att.masked_fill(~mask, float("-inf"))
            return F.softmax(att, dim=-1) @ v
        same = (four_lines() - F.scaled_dot_product_attention(q, k, v, is_causal=True)).abs().max().item()
        st.caption(f"B = 4, 12 heads, T = 1,024 on {d}: four lines {median_ms(four_lines, d):.1f} ms, "
                   f"F.scaled_dot_product_attention {median_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), d):.1f} ms; largest difference {same:.1e}.")

    # ---- rung 5
    st.markdown("### Rung 5 · Nice numbers: multiples of a power of 2")
    st.caption("好數字：2 的次方的倍數")
    chapter(7614, "nice/ugly numbers. vocab size 50257 → 50304, 93ms")
    st.code('''# Rung 5: pad the vocabulary up to a multiple of 128 = 2^7. GPU kernels work in tiles of 32, 64 or 128 numbers; 50,257 = 29 x 1733
# has no factor of 2, so the last tile of the classifier's matmul is ragged and needs a slow extra pass.
model = GPT(GPTConfig(vocab_size=50304))   # 50,304 = 2^7 x 3 x 131. The 47 extra tokens never occur in the data,
                                           # so their rows are never looked up and training pushes their logits down''', language="python")
    st.caption("What counts is how many factors of 2 a size has, not whether it is a power of 2: GPT-2's 768 = 2⁸ × 3 divides by 256. Study note 27 has the sources. "
               "要緊的是一個大小含多少個 2 的因數，而不是它是否 2 的次方。")
    if st.button(f"50,257 vs 50,304 on {d}", key="sp_nice"):
        h = torch.randn(4096, 768, device=d)
        ms = {V: median_ms(lambda W=torch.randn(V, 768, device=d): h @ W.T, d) for V in (50257, 50304)}
        st.caption(f"lm_head's matmul (4,096 × 768 times 768 × V) on {d}: 50,257 rows {ms[50257]:.1f} ms, 50,304 rows {ms[50304]:.1f} ms. "
                   "50,304 = 2⁷ × 3 × 131; the gain in the video comes from the A100's kernels.")

    added_so_far(2)
    st.markdown("Next → **6 · Training settings**  \n:small[下一頁從 AdamW 的超參數開始。]")


# ---------------------------------------------------------------------------------------------------- 6 · Section 3
with t_s3:
    st.header("Section 3 · Training settings")
    st.caption("第三節 · 訓練設定")
    st.markdown("**Reference: GPT-3.** The GPT-2 paper gives no training details, so Karpathy takes them from the GPT-3 paper "
                "(Brown et al. 2020, Appendix B), whose GPT-3 Small is about the size of GPT-2 124M.")
    st.caption("參照 GPT-3：GPT-2 論文沒有寫訓練細節，所以 Karpathy 改用 GPT-3 論文（Brown 等人，2020，附錄 B）的設定；"
               "GPT-3 Small 和 GPT-2 124M 大小相近。")
    training_loop("settings")
    st.markdown("In the video's order (2:14:55 – 2:46:52): **01** AdamW hyperparameters → **02** gradient clipping → "
                "**03** learning-rate schedule → **04** batch-size schedule (skipped), weight decay, fused AdamW → "
                "**05** gradient accumulation. Next tab: **7 · Data parallel (DDP)**.")
    st.caption("依影片順序（2:14:55 – 2:46:52）：01 AdamW 超參數 → 02 梯度裁剪 → 03 學習率排程 → "
               "04 批次大小排程（略過）、權重衰減、融合 AdamW → 05 梯度累積。下一個分頁：7 · 資料平行（DDP）。")
    st.caption("Lecture settings and local CPU experiments are labelled separately. · 影片設定與本機 CPU 實驗分開標示。")
    shape_box({"s3-adamw", "s3-clip", "s3-lr", "s3-decay", "s3-accum"}, "every reshape in this tab · 本頁的每個形狀")

    st.subheader("01 · AdamW hyperparameters")
    st.caption("AdamW 超參數")
    chapter(8095, "AdamW and gradient clipping · 優化器與裁剪")
    st.markdown("Starting from the first training loop, change the optimizer before changing the model. "
                "β₁ = 0.9 smooths signed gradients. β₂ = 0.95 smooths their squares. After bias correction, divide the first estimate "
                "by the square root of the second plus ε = 1e−8. The small ε keeps a zero denominator safe.")
    st.caption("沿用第一節的模型。β₁ 保留梯度方向的歷史，β₂ 保留梯度平方的歷史。修正初期偏差後，以前者除以後者的平方根加 ε，避免除以零。")
    st.code("optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8)", language="python")
    st.caption("The lecture's line at this point (build-nanogpt commit 105f117). The rate comes from the schedule in 03; "
               "parameter groups, weight decay and fused AdamW are added in 04. · 影片此時的寫法。學習率在 03 改由排程決定；"
               "參數分組、權重衰減和融合 AdamW 在 04 才加入。")
    st.markdown("""
| AdamW setting · :small[設定] | What it changes · :small[影響] |
|---|---|
| `lr` | 3e-4 here; from 03 on, set at every update by the schedule (peak 6e-4). :small[此時為 3e-4；從 03 起每次更新由排程設定（峰值 6e-4）。] |
| `β₁ = 0.9` | Mix 90% of the old m with 10% of the current gradient. :small[保留舊 m 的 90%，加入當前梯度的 10%。] |
| `β₂ = 0.95` | Mix 95% of the old v with 5% of the squared gradient. :small[保留舊 v 的 95%，加入當前梯度平方的 5%。] |
| `eps = 1e-8` | Add ε after the square root to keep the denominator positive. :small[開根號後才加 ε，避免分母為零。] |
""")
    st.caption("These are the reproduction settings. Each parameter has its own m and v. Only optimizer.step() advances them. "
               "· 這是重現版設定。每個參數各有自己的 m、v，只有 optimizer.step() 才會更新它們。")
    spike = [.1] * 3 + [2.] + [.1] * 16
    moments = pd.DataFrame({f"β₂ = {beta}": [r["v"] for r in s3.adam_steps(spike, beta)] for beta in (.95, .999)})
    moments.index = range(1, len(spike) + 1)
    st.line_chart(moments, height=200)
    st.caption("CPU · Raw second moment v after a single spike on update 4. Smaller β₂ reacts faster and forgets faster. "
               "· 第四次更新出現尖峰。圖中是未修正的二階動量 v，β₂ 較小時反應更快，衰減也更快。")

    st.subheader("02 · Global gradient norm")
    st.caption("全域梯度裁剪")
    chapter(8239, "Clip after backward · 反向傳播後裁剪")
    st.markdown("Clip once after all backward calls for this update. All gradients share one scale factor. "
                "Log the returned norm to see spikes even when clipping is active.")
    st.caption("這次更新所需的梯度全部累積完才裁剪。把所有梯度當成長向量，超過上限才按同一比例縮小。函式傳回裁剪前的長度。")
    st.code("loss.backward()\nnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\nopt.step()", language="python")
    clip_rows = []
    for pair in [(3., 4.), (.3, .4)]:
        length, clipped = s3.clip_pair(*pair)
        clip_rows.append({"before · 原梯度": str(pair), "returned norm · 回傳值": length,
                          "after · 裁剪後": str(tuple(round(v, 6) for v in clipped)), "new norm · 新範數": math.hypot(*clipped)})
    st.dataframe(pd.DataFrame(clip_rows), hide_index=True)
    st.caption("Two CPU tensors. This caps the gradient norm, not the length of the AdamW update. · 兩個 CPU 張量。裁剪限制梯度長度，AdamW 還會依動量和學習率決定更新量。")

    st.subheader("03 · Warm-up and cosine decay")
    st.caption("熱身與餘弦衰減")
    chapter(8466, "Learning-rate schedule · 學習率排程")
    st.markdown(f"The lecture counts optimizer updates. Warm up for {s3.WARMUP:,} updates, then ease from {s3.PEAK:g} to {s3.FLOOR:g}. "
                f"Index zero uses peak / {s3.WARMUP}. The floor is at the boundary {s3.STEPS:,}, just after the final update index. "
                "Every parameter group uses the same step. At 2:21 the video's code uses a short demo schedule "
                "(warm-up 10, 50 steps in all); the values used here are set later, at about 3:19.")
    st.caption(f"按優化器更新次數計算。先熱身 {s3.WARMUP:,} 次更新，再從 {s3.PEAK:g} 平滑降到 {s3.FLOOR:g}。"
               f"第 0 步用峰值 / {s3.WARMUP}，最低值落在邊界 {s3.STEPS:,}，就在最後一個更新編號之後。每個參數組都用同一步數。"
               "影片在 2:21 先用短的示範排程（熱身 10 步、共 50 步），這裡的數值要到約 3:19 才設定。")
    chapter(8519, "Apply the rate to every group · 逐組設定學習率")
    schedules = ["cosine", "constant", "linear", "exponential"]
    middle = (s3.WARMUP + s3.STEPS) // 2
    points = sorted(set(range(0, s3.STEPS, 64)) | {s3.WARMUP - 1, s3.WARMUP, middle, s3.STEPS})
    rates = pd.DataFrame({name: [s3.get_lr(i, name) for i in points] for name in schedules}, index=points)
    rates.index.name = "step"
    st.line_chart(rates.reset_index(), x="step", y=schedules, height=250)
    st.caption("Cosine follows the lecture. The three comparisons share the same warm-up. Constant stays at peak, linear removes equal amounts, "
               "exponential keeps a fixed fraction per update. These curves show rates, not model loss.")
    st.caption("影片採用餘弦衰減。另三條曲線共用相同熱身。固定排程維持峰值，線性每次減去等量，指數每次乘上固定比例。圖中只比較學習率。")
    sample_rates = rates.loc[[0, s3.WARMUP - 1, middle, s3.STEPS]].reset_index()
    st.dataframe(sample_rates.style.format({name: "{:.6e}" for name in schedules}), hide_index=True)
    st.caption("At the midpoint of decay, linear and cosine cross. Their rates differ on either side. · 衰減中點的線性與餘弦學習率相同，中點前後兩者有別。")
    with st.expander("get_lr · :small[計算學習率，再交給 AdamW]"):
        st.code(inspect.getsource(s3.get_lr), language="python")
        st.code("lr = get_lr(step, schedule='cosine')\nfor group in opt.param_groups:\n    group['lr'] = lr\nopt.step()", language="python")

    st.subheader("04 · Batch-size schedule, weight decay and fused AdamW")
    st.caption("批次大小排程、權重衰減與融合 AdamW")
    chapter(8781, "Batch-size schedule: skipped · 批次大小排程：略過")
    st.markdown("GPT-3 starts with small batches and grows them. Karpathy skips this: it complicates the count of tokens per "
                "update, and it only speeds training up. The batch size stays fixed.")
    st.caption("GPT-3 先用小批次再逐步加大。Karpathy 略過這一步：它令每次更新的 token 數難以計算，而且只是加快訓練。批次大小保持不變。")
    chapter(8927, "Weight decay on matrices only · 只對矩陣做權重衰減")
    st.markdown("Weight decay 0.1 (PyTorch's default is 0.01). Each update also pulls every decayed weight toward 0 by "
                "lr × 0.1 × w, whatever its gradient. Decay the matrices and embeddings (`p.dim() >= 2`); "
                "leave biases and LayerNorm vectors alone. The optimizer now takes two parameter groups.")
    st.caption("權重衰減 0.1（PyTorch 預設 0.01）。每次更新，不論梯度，每個要衰減的權重都再往 0 拉 lr × 0.1 × w。"
               "矩陣和嵌入表（p.dim() >= 2）衰減，偏置和 LayerNorm 向量不衰減。優化器從此接收兩個參數組。")
    st.markdown("""
| AdamW setting · :small[設定] | What it changes · :small[影響] |
|---|---|
| `params` | Two groups: matrices with decay, vectors without. :small[兩組：矩陣衰減，向量不衰減。] |
| `weight_decay` | 0.1 for matrices, 0 for vectors. Applied once per update. :small[矩陣設 0.1，向量設 0，每次更新套用一次。] |
""")
    with torch.device("meta"):
        grouped = s3.groups(GPT(GPTConfig(vocab_size=50304)))
    st.dataframe(pd.DataFrame([{"decay · 衰減": g["weight_decay"], "tensors · 張量": len(g["params"]),
                                "parameters · 參數": sum(p.numel() for p in g["params"])} for g in grouped]), hide_index=True)
    st.caption("Shape counts for V = 50,304 with tied weights counted once. No GPU timing here. · 依形狀計數，共用權重只算一次。此處未量測 GPU 時間。")
    st.caption("See Study notes → Weight decay for a one-step CPU comparison. · 到學習筆記的「權重衰減」看一次 CPU 更新的對照。")
    chapter(9103, "Fused AdamW · 融合 AdamW")
    st.markdown("Fused AdamW (`fused=True`) updates every tensor in one kernel instead of looping over them. It needs CUDA, so the code "
                "checks for it first. In the video the step goes from about 93 to 90 ms.")
    st.caption("融合 AdamW（fused=True）用一個核心更新所有張量，不再逐一迴圈。它需要 CUDA，所以程式先檢查。影片中每步由約 93 毫秒降到 90 毫秒。")
    with st.expander("Optimizer source · :small[查看分組與融合條件]"):
        st.code(inspect.getsource(s3.groups) + "\n" + inspect.getsource(s3.optimizer), language="python")

    st.subheader("05 · Gradient accumulation")
    st.caption("梯度累積")
    chapter(9249, "Build one large batch · 合成大批次")
    st.markdown("[GPT-3 Table 2.1](https://arxiv.org/pdf/2005.14165#page=8) lists 0.5M tokens per update for Small and 1M for XL. "
                "The reproduction chooses 524,288. Reuse memory for each micro-batch while keeping the gradients. "
                "This saves activation memory but still processes every token.")
    st.caption("GPT-3 Small 的目標是每步約 50 萬個 token，XL 是 100 萬。重現版選 524,288。"
                "每輪反向傳播後可重用中間結果佔用的記憶體，梯度則留下來。所有 token 仍要逐一計算。")
    st.code(inspect.getsource(s3.accum_steps), language="python")
    st.dataframe(pd.DataFrame([dict(B=b, T=1024, ranks=r, micro_steps=s3.accum_steps(b, 1024, r), tokens_per_update=s3.TOTAL)
                               for b, r in [(16, 1), (16, 8), (64, 8)]]), hide_index=True)
    training_loop("accum")
    proof = s3.accumulation_example()
    runs = proof["runs"]
    st.markdown("**How the gradient builds up** · One weight, four CPU passes")
    st.caption("梯度如何累積 · 單一權重，四輪 CPU 小實驗")
    st.markdown("Teal bars show each contribution. The orange line tracks `.grad`. The dashed line is the full batch.")
    st.caption("橫軸為反向輪次，縱軸為梯度。綠柱為每輪加入的梯度，橙線為累計 .grad，虛線為整批一次算出的梯度。")
    st.altair_chart(gradient_plot(runs), width="stretch")
    st.markdown("For equally sized micro-batches, divide each mean loss by the number of micro-steps before backward. "
                "Clear gradients once at the start and update once at the end.")
    st.caption("等大小的小批次各自已算平均。反向傳播前要再除以累積次數，整輪只清空一次梯度、更新一次權重。")
    st.markdown("Each forward produces its own logits and mean loss. Backpropagate immediately and keep the parameter gradients. "
                "Add detached losses only for reporting.")
    st.caption("每批的 logits 用來算當批的 loss，隨即反向傳播。保留的是參數的梯度。另加總脫離計算圖的 loss 供顯示。")
    st.markdown("### Why divide by four?")
    st.caption("為甚麼要除以四？")
    chapter(9602, "Andrej Karpathy’s toy example · 線性回歸小實驗")
    st.markdown("This reproduction switches from the chart’s single weight to a linear layer. Both paths use the same four inputs, "
                "16 features per input and one output. The weights stay fixed throughout.")
    st.caption("依影片重寫。這裡把圖中的單一權重換成線性層。兩種做法共用四筆資料，每筆有 16 個特徵、預測一個值，全程保持權重不變。")
    st.markdown("**A · One batch.** `mse_loss` averages the four squared errors. One backward call gives the gradient of that mean.")
    st.caption("整批算一次。四個平方誤差已取平均，反向一次就得到平均損失的梯度。")
    st.code("""import torch
from torch.nn.functional import mse_loss

torch.manual_seed(1337)
net = torch.nn.Linear(16, 1, bias=False, dtype=torch.float64)
x = torch.randn(4, 16, dtype=torch.float64)
y = torch.randn(4, 1, dtype=torch.float64)

full = mse_loss(net(x), y)
full.backward()
grad_a = net.weight.grad.clone()
print(full.item(), grad_a.norm().item())""", language="python")
    st.markdown("**B · Four micro-batches.** Each loss covers one example. Backward adds gradients, so divide each loss "
                "by `K = 4` before calling `backward()`. Only the value from `loss.item()` goes into the log.")
    st.caption("逐筆算四次。每次反向都會把梯度加進去，所以每筆損失要先除以四。另用 loss.item() 記錄數值。")
    st.latex(r"\nabla_w\left(\frac{L_1+L_2+L_3+L_4}{4}\right)=\sum_{i=1}^4\nabla_w\left(\frac{L_i}{4}\right)")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1337)
        comparisons = s3.mse_comparison()
    st.code("""net.zero_grad(set_to_none=True)
K = len(x)  # four equal micro-batches of one example
total = 0.0
for i in range(K):
    loss = mse_loss(net(x[i]), y[i]) / K
    total += loss.item()
    loss.backward()

grad_b = net.weight.grad
print(total, grad_b.norm().item())
torch.testing.assert_close(grad_b, grad_a)""", language="python")
    st.markdown("**Run A, then B.** Remove `/ K` in B to reproduce the middle row. The final assertion will then fail.")
    st.caption("先執行 A，再執行 B。把 B 的 / K 刪掉，就會得到下表中間一列，最後的梯度比對也會失敗。")
    baseline = comparisons[0][1]
    st.dataframe(pd.DataFrame([
        {"Method": method, "Backward calls": calls, "Logged loss": loss, "Gradient norm": grad.norm().item(),
         "Max |Δgrad| vs A": (grad - baseline).abs().max().item()}
        for (method, calls), (loss, grad) in zip(
            [("A · Full batch", 1), ("B · No division", 4), ("B · Divide by 4", 4)], comparisons)
    ]).style.format({"Logged loss": "{:.6f}", "Gradient norm": "{:.6f}", "Max |Δgrad| vs A": "{:.2e}"}), hide_index=True)
    st.markdown("Without division both the logged loss and the gradient norm are **4×** the full-batch values. "
                "With division, all 16 gradient entries match up to rounding. Dividing just the log after backward cannot fix `.grad`.")
    st.caption("漏除時，累計損失與梯度範數都是整批的四倍。先除再反向，16 個梯度分量就和整批一致，只差浮點誤差。事後只把顯示值除以四，梯度仍會大四倍。")

    with st.expander("Where the loop repeats · :small[哪幾行要重複]"):
        st.code(inspect.getsource(s3.train_step), language="python")
    st.markdown("**One weight through AdamW**")
    st.caption("追蹤一個權重如何更新。以下沿用上方圖表的純量例子。")
    st.markdown(f"**CPU example**　`loss = (w − y)²`　`w = 1`　`y = {proof['targets']}`")
    st.dataframe(pd.DataFrame(runs["split"]), hide_index=True)
    st.caption("The gradient changes on backward. AdamW reads the final clipped value once. The next zero_grad clears the gradient "
               "and preserves the two moments. Blank cells mean no value has been stored. · 每輪反向傳播累積梯度。"
               "AdamW 只讀取一次裁剪後的梯度。下一次清空梯度時會保留動量。空格表示尚無數值。")
    st.dataframe(pd.DataFrame([{"path · 做法": name, "before clip": runs[key][-4]["grad"],
                                "after clip": runs[key][-3]["grad"], "updated w": runs[key][-2]["w"]}
                               for key, name in [("full", "Full batch · 整批"), ("split", "Mean · 分批平均"),
                                                 ("sum", "Missing division · 漏除"), ("clear", "Clear each time · 每輪清空")]]),
                 hide_index=True)
    st.caption("Compare before clipping. Clipping can hide a missing division, and so can AdamW: its first step is about "
               "lr × sign(gradient), so a constant scale cancels. The bug still shows in the logged loss and fully under SGD. "
               "If valid token counts differ, weight each mean by its fraction of the total valid tokens. · "
               "先比對裁剪前的梯度。裁剪和 AdamW 都可能掩蓋漏除：AdamW 第一步約為 lr × 梯度的正負號，固定倍數會抵消。"
               "這個錯誤仍會出現在記錄的 loss，用 SGD 時也會完整顯現。若各批有效 token 數不同，要按有效 token 比例加權。")
    with st.expander("CPU example source · :small[查看對照程式]"):
        st.code(inspect.getsource(s3.accumulation_example), language="python")

with t_ddp:
    st.header("Section 3 · Data parallel training (DDP)")
    st.caption("第三節 · 多 GPU 資料平行訓練")
    st.markdown("In the video's order (2:46:52 – 3:10:21): **A** launch → **B** passes per worker → **C** split the data → "
                "**D** the extra token → **E** average gradients → **F** when to synchronize → **G** what rank 0 prints → "
                "**G2** close the process group → **H** the last slice. Previous: **6 · Training settings**. "
                "Next: **8 · Data and evaluation**.")
    st.caption("依影片順序（2:46:52 – 3:10:21）：A 啟動 → B 每個程序的反向輪數 → C 分配資料 → D 多讀一個 token → "
               "E 平均梯度 → F 何時同步 → G rank 0 印甚麼 → G2 關閉程序群組 → H 最後一段資料。上一個分頁：6 · 訓練設定；下一個：8 · 資料與評估。")
    shape_box({"s3-ddp"}, "every reshape in this tab · 本頁的每個形狀")

    st.subheader("06 · Distributed data parallel")
    st.caption("分散式資料平行")
    chapter(10012, "One replica per process · 每個程序一份模型")
    st.markdown("**Rank 0 can be one of eight workers.** In this script, `RANK` being present selects DDP. "
                "`rank == 0` selects the worker that reports the result. `WORLD_SIZE` counts all workers. "
                "With one worker per GPU, eight workers use eight GPUs.")
    st.caption("這份程式用 RANK 環境變數判斷是否啟用 DDP。rank 0 是負責輸出結果的程序。"
               "WORLD_SIZE 計算所有程序，採用一個程序配一張 GPU 時，八個程序才對應八張卡。")
    training_loop("ddp")
    st.markdown("### A · Start one process per GPU")
    chapter(10120, "How torchrun assigns ranks · 啟動與程序編號")
    ddp_detail("launch")
    chapter(10219, "Choose the local device · 選擇這台主機上的裝置")
    st.markdown("On a single host with two GPUs, each process picks its device with `LOCAL_RANK`. "
                "`RANK` is global. On a second host with four GPUs per host, global rank 4 can use local GPU 0.")
    st.caption("圖中是一台主機配兩張卡。LOCAL_RANK 用來選本機裝置，RANK 用來分資料。"
               "若有兩台主機各四張卡，第二台的 rank 4 可以用當地的 GPU 0。")
    st.dataframe(pd.DataFrame([
        ("Python", 0, 0, 1, "Off", "Yes"),
        ("torchrun · 1 worker", 0, 0, 1, "On", "Yes"),
        ("torchrun · 8 workers", 0, 0, 8, "On", "Yes"),
        ("Same run · worker 3", 3, 3, 8, "On", "No"),
    ], columns=["One host", "RANK", "LOCAL_RANK", "WORLD_SIZE", "DDP", "Prints the result"]), hide_index=True)
    st.markdown("Plain Python uses the defaults in this script. The last two rows show different workers in the same run.")
    st.caption("最後兩列屬於同一次訓練。所有程序都做反向傳播與權重更新。單獨執行 Python 時，程式也會把 rank 預設為 0。")
    st.markdown("### B · Keep the global batch fixed")
    chapter(10356, "Backward passes per worker · 每個程序要做幾輪反向傳播")
    ddp_detail("passes")
    st.markdown("Each bar counts backward passes **per worker**. Divide 524,288 targets by 16 × 1,024 targets per pass "
                "and by the number of workers. Eight workers each do four passes, then each updates once. "
                "The chart counts passes only; measure communication time for real speed.")
    st.caption("固定每次更新的 token 總數。程序由一個增加到八個，每個程序的反向輪數從 32 降至 4。"
               "這張圖只計次數，實際速度還要量通訊時間。")
    st.code(inspect.getsource(s3.accum_steps), language="python")
    st.markdown("**Launch from the repository folder.** Each command runs one update of a tiny GPT. "
                "Use the Python environment where you installed the app.")
    st.caption("在專案資料夾內，用執行 Streamlit 的 Python 環境啟動。每行各跑一次小模型更新，不需要下載權重。")
    chapter(10499, "Start workers from the terminal · 從終端機啟動")
    st.code("""python ddp_demo.py
torchrun --master-addr=127.0.0.1 --nproc-per-node=1 ddp_demo.py
torchrun --master-addr=127.0.0.1 --nproc-per-node=2 ddp_demo.py
torchrun --master-addr=127.0.0.1 --nproc-per-node=8 ddp_demo.py""", language="bash")
    st.markdown("The lecture uses `torchrun --standalone --nproc-per-node=8` on one host. "
                "Our local commands specify loopback for the rendezvous. On a CPU they use Gloo. "
                "On CUDA, give each worker a distinct visible GPU and use NCCL.")
    st.caption("影片在一台主機啟動八個程序。本機指令讓程序透過回環位址會合。CPU 使用 Gloo，"
               "CUDA 使用 NCCL，每個程序需有一張獨立可見的 GPU。")
    with st.expander("Launch and cleanup · :small[從啟動到釋放程序群組]"):
        st.code(inspect.getsource(ddp_demo.main), language="python")

    st.markdown("### C · Split the stream before training")
    chapter(10652, "Give each worker a different slice · 分配不同的資料區段")
    st.markdown("**Two workers, two rounds.** Each box shows eight input positions in the terminal demo. "
                "Read each row from left to right. Without a split, both workers compute the same examples.")
    st.caption("每列是一個程序，左邊是第一輪，右邊是第二輪。數字是資料中的位置。上圖兩個程序讀到一樣的資料，下圖才把工作分開。")
    ddp_detail("split")
    st.markdown("Start at `rank × B × T`. Advance by `world_size × B × T` each round. "
                "If you only change the start, rank 0 catches up to rank 1’s first slice in round two.")
    st.caption("兩個程序各讀 8 個位置，起點相差 8，每輪要跳 16。若只改起點，rank 0 第二輪就會重讀 rank 1 第一輪的資料。")
    st.code(inspect.getsource(s3.rank_window), language="python")
    st.markdown("### D · Why read one extra token?")
    st.caption("為甚麼要多讀一個 token？")
    ddp_detail("shift")
    st.markdown("Rank 0 predicts position 8 from position 7. Rank 1 uses position 8 as its first input to predict 9. "
                "Sharing the boundary token still gives each worker different prediction targets.")
    st.caption("箭頭由輸入 x 指向答案 y。位置 8 同時是 rank 0 的最後一個答案和 rank 1 的第一個輸入，兩邊預測的目標各不相同。")
    st.markdown("The demo uses 32 groups of eight targets, 256 in total. With two workers, each processes 16 groups. "
                "The table below switches back to the lecture's settings.")
    st.caption("終端機範例用 32 組、每組 8 個目標，共 256 個。兩個程序各處理 16 組。下表換回影片的設定。")
    with st.expander("Demo inputs · :small[小實驗的資料分配]"):
        st.code(inspect.getsource(ddp_demo.local_batches), language="python")
    st.markdown("**Lecture offsets** · B = 16, T = 1,024, 8 workers")
    st.dataframe(pd.DataFrame([{"rank": rank, "first input start": s3.rank_window(rank, 8, 16, 1024, 0)[0],
                                "next input start": s3.rank_window(rank, 8, 16, 1024, 1)[0]} for rank in range(8)]), hide_index=True)
    st.caption("表內為影片設定下的 token 起點。")
    st.markdown("### E · Average gradients on every replica")
    chapter(10792, "Wrap the model · 用 DDP 包裝模型")
    st.code("""model = model.to(device)
if ddp:
    model = DDP(model, device_ids=[local_rank] if cuda else None)""", language="python")
    chapter(10865, "Follow one gradient through all-reduce · 追蹤一個梯度")
    ddp_detail("gradients")
    st.markdown("Suppose one weight has local gradients 2 and 6 after equal amounts of work. "
                "During synchronized backward, DDP gives both replicas 4 **before clipping**. "
                "Every worker clips the full gradient vector and runs AdamW on its own copy.")
    st.caption("假設兩邊樣本數相同，某個權重的本地梯度是 2 和 6。同步反向傳播後，兩份模型都得到 4。"
               "各自再做全域梯度裁剪和一次更新。")
    st.markdown("### F · Decide when to synchronize")
    chapter(10948, "Compare two schedules · 比較兩種同步時機")
    ddp_detail("sync")
    st.markdown("Each column is a backward pass. Default DDP synchronizes gradients on every pass. "
                "For four equal micro-batches, divide each loss by four and call backward immediately. "
                "Defer gradient communication for the first three passes. The fourth includes all four contributions.")
    st.caption("上排每輪都同步。下排前三輪只累積本地梯度，最後一輪一起平均。每格代表一次反向傳播，"
               "一次同步可能分成多批通訊。DDP 已跨程序取平均，這裡只除以本地輪數。")
    chapter(10982, "Keep forward and backward together · 前向和反向要在同一個區塊")
    st.markdown("The lecture toggles `require_backward_grad_sync`. The demo uses the public "
                "[no_sync()](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.no_sync) "
                "context around **both** operations. Only a detached loss goes into the running total.")
    st.caption("影片直接切換同步旗標。範例用 no_sync() 包住前向和反向，最後一輪才離開。記錄 loss 的副本會先 detach。")
    st.markdown("**If you type the lecture's line, put it before the forward pass.** In the video it sits just before "
                "`loss.backward()`, but DDP reads the flag in the forward pass, so each forward sees the value set one "
                "micro-step earlier. Micro-step 0 sees True, left over from the previous update; every later forward sees "
                "False. So only the first micro-batch of each update is averaged, the other K − 1 stay local, and the copies "
                "drift apart without an error. build-nanogpt later moved the line above the forward pass (\"added after "
                "video\"). `test_section3.py` checks both placements against one large batch, and with three micro-batches "
                "checks which ones are averaged.")
    st.caption("若照影片寫旗標，要放在前向傳播之前。影片把它放在 loss.backward() 前一行，但 DDP 在前向傳播時就讀這個旗標，"
               "所以每次前向看到的都是上一個小步設下的值。第 0 個小步看到 True，那是上一次更新留下的；之後每次前向都看到 False。"
               "結果每次更新只有第一個小批次的梯度被平均，其餘 K − 1 個留在本地，各份模型會在沒有錯誤訊息的情況下逐漸不同。"
               "build-nanogpt 之後把這行移到前向傳播之前（註明 added after video）。test_section3.py 會用一個大批次核對兩種位置，"
               "並用三個小批次核對哪幾個被平均。")
    with st.expander("The lecture's flag, placed before forward · :small[旗標的正確位置]"):
        st.code(inspect.getsource(s3.lecture_backward), language="python")
    update = inspect.getsource(s3.train_step)
    st.code(textwrap.dedent(update[update.index("    for i,"):update.index("    if distributed:")]), language="python")

    st.markdown("### G · What should rank 0 print?")
    chapter(11133, "Average the detached loss · 另外平均顯示用的損失")
    ddp_detail("report")
    st.markdown("For equal target counts, local mean losses of 1 and 3 give a global mean of 2. "
                "Every worker must join this reduction; if only rank 0 calls it, the run hangs. Only the final print belongs "
                "inside the rank 0 condition. The lecture uses `ReduceOp.AVG`, which only NCCL supports, so the CPU demo "
                "(Gloo) sums and then divides by the number of workers.")
    st.caption("兩邊有效目標數相同時，局部平均損失 1 和 3 的全域平均是 2。每個程序都要參與 all_reduce，只讓 rank 0 呼叫會卡住。"
               "只有最後的 print 放在 rank 0 的條件裡。影片用 ReduceOp.AVG，但只有 NCCL 支援；CPU 範例用 Gloo，所以先加總再除以程序數。")
    st.code(textwrap.dedent(update[update.index("    if distributed:"):update.index("    norm =")]), language="python")
    chapter(11230, "Count work across all ranks · 全部程序的吞吐量")
    st.markdown("For one complete update, global tokens/s = `B × T × WORLD_SIZE × K / elapsed_seconds`. "
                "Time the whole step, including synchronization. K counts local passes.")
    st.caption("每秒 token 數要把所有程序的工作量算進去，計時也要包含同步。")
    st.markdown("### G2 · Who closes the process group?")
    chapter(10594, "The warning at exit · 程序結束時的警告")
    st.markdown("A process group tells PyTorch which workers communicate. Our GPU workers use "
                "[NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) "
                "(NVIDIA Collective Communications Library, pronounced *nickel*). Our CPU demo uses Gloo. "
                "DDP asks this backend to exchange gradients. The training code separately reduces the loss for logging.")
    st.caption("程序群組決定哪些程序一起通訊。GPU 範例由 NCCL 傳資料，CPU 示範使用 Gloo。"
               "DDP 負責安排梯度同步，顯示用的 loss 由訓練程式另外彙總。")
    ddp_detail("cleanup")
    st.markdown("Both workers call the same collectives in the same order. Only rank 0 prints. "
                "The diagram follows the final loss report. The training step also updates both replicas.")
    st.caption("看兩條路徑。兩邊依相同順序參與集體通訊，各自更新模型。只有 rank 0 印結果，兩邊都要釋放群組。")
    chapter(11247, "Release the process group · 各程序結束時釋放群組")
    st.markdown("**One group per run in this demo.** After successful initialization, put the full training loop "
                "inside `try`. Keep cleanup outside the loop and outside the logging condition.")
    st.caption("這個範例只建一個群組。初始化成功後，整段訓練放進 try。清理放在訓練迴圈和輸出條件之外。")
    st.code("""if ddp:
    dist.init_process_group(backend="nccl" if cuda else "gloo")
try:
    # Build the model and run all training steps here.
    stats = train_step(model, opt, batches, step=0)
    if master_process:
        print(stats["loss"])
finally:
    if ddp:
        dist.destroy_process_group()""", language="python")
    st.markdown("Each worker [releases its communication resources](https://docs.pytorch.org/docs/stable/distributed.html#shutdown) "
                "after the last use. Python also runs `finally` when an exception leaves `try`. "
                "A missing worker can still leave peers waiting in a collective. "
                "Plain Python skips group setup and cleanup. Even a one-worker torchrun creates and closes a group here. "
                "Closing the group does not clear gradients or delete the model.")
    st.caption("每個程序用完後都要釋放通訊資源。一般 Python 例外離開 try 時仍會執行 finally。若有程序缺席，"
               "其他程序仍可能卡在通訊。直接跑 Python 會略過建組和清理。這裡用 torchrun 啟動一個程序也要清理。"
               "清理群組不會清空梯度或刪除模型。")
    chapter(11303, "Reach the underlying GPT · 取得原始模型")
    st.markdown("The lecture uses `raw_model = model.module if ddp else model` to call a GPT-specific optimizer helper. "
                "Here `optimizer(model)` reads parameters directly. Train through the wrapper.")
    st.caption("影片用原始模型呼叫 GPT 自訂方法。這裡的 optimizer 直接讀取參數。訓練時仍透過 DDP 包裝的模型做前向傳播。")
    with st.expander("Complete update · :small[查看一次完整更新]"):
        st.code(update, language="python")

    st.markdown("### H · Check the last slice")
    chapter(11341, "Compare the same examples · 單卡與多卡讀到相同的資料嗎？")
    ddp_detail("boundary")
    st.markdown("Two workers read eight inputs each, so one round needs 16 inputs plus one last target (17 tokens). "
                "After each batch, **every worker checks from its own position** whether another whole round still fits, "
                "and if not returns to its own start (`B × T × rank`). With a stream of **33 tokens**, rank 0 at 16 needs "
                "33 and continues; rank 1 at 24 needs 41, so it returns to 8 and reads 8–15 again. The workers are now out "
                "of step, and one worker alone would have read different examples. Compare target positions before comparing loss.")
    st.caption("兩個程序各讀 8 個輸入，一輪要 16 個輸入加最後一個答案（17 個 token）。每讀完一批，每個程序都從自己的位置判斷"
               "下一整輪是否還放得下；放不下就回到自己的起點（B × T × rank）。資料有 33 個 token 時，rank 0 在 16，需要 33，可以繼續；"
               "rank 1 在 24，需要 41，於是回到 8，再讀一次 8–15。兩個程序因此不同步，單卡讀到的樣本也不一樣。先比對目標位置，再比較 loss。")
    with st.expander("The lecture's rank-aware DataLoaderLite · :small[按 rank 分配的資料載入器]"):
        st.code(inspect.getsource(DataLoaderLite), language="python")
    st.markdown("The terminal demo slices with `rank_window`, using exactly 257 tokens for 256 predictions, so no reset "
                "happens. (The lecture's loader would need 8 × (workers − 1) spare tokens, because the last rank checks from "
                "further along.) Run it with one and two workers and compare the reported loss and pre-clip norm within "
                "floating-point tolerance.")
    st.caption("終端機範例用 rank_window 切資料，257 個 token 剛好預測 256 次，不會重設。（影片的載入器要多留 8 × (程序數 − 1) "
               "個 token，因為最後一個 rank 從更後面的位置判斷。）用一個和兩個程序執行，核對 loss 和裁剪前範數，容許浮點運算誤差。")

with t_eval:
    st.header("Section 3 · Data and evaluation")
    st.caption("第三節 · 資料與評估")
    st.markdown("In the video's order (3:10:21 – 3:43:05): **07** token shards → **08** validation, sampling and "
                "checkpoints → **09** HellaSwag scoring, then the long run. Previous: **7 · Data parallel (DDP)**. Next: **9 · Results**.")
    st.caption("依影片順序（3:10:21 – 3:43:05）：07 分片讀取 → 08 驗證、取樣與存檔 → 09 HellaSwag 評分，然後開始長時間訓練。"
               "上一個分頁：7 · 資料平行（DDP）；下一個分頁：9 · 結果。")
    shape_box({"s3-data", "s3-eval", "s3-hella"}, "every reshape in this tab · 本頁的每個形狀")

    st.subheader("07 · Datasets and token shards")
    st.caption("資料集與分片讀取")
    chapter(11421, "Which data: GPT-2, GPT-3, FineWeb-Edu · 用甚麼資料")
    st.markdown("""
| Dataset · 資料集 | Made by · 出處 | What it is · 內容 | Released? · 有公開嗎 |
|---|---|---|---|
| WebText | OpenAI, GPT-2 (2019) | Pages linked from Reddit posts with at least 3 karma, 40 GB. :small[Reddit 上至少 3 karma 的貼文所連結的網頁，40 GB。] | No. [OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext) is an open copy, 8,013,769 documents. :small[沒有。OpenWebText 是開放的仿製版。] |
| GPT-3 mix | OpenAI, GPT-3 (2020) | Filtered Common Crawl, WebText2, two book sets and Wikipedia. :small[過濾後的 Common Crawl、WebText2、兩套書籍和維基百科。] | No. :small[沒有。] |
| RedPajama / SlimPajama | Together, Cerebras (2023) | Common Crawl, C4, GitHub, books, arXiv, Wikipedia, StackExchange. SlimPajama is the cleaned, deduplicated 627B-token version. :small[SlimPajama 是清理並去重後的 6,270 億 token 版本。] | Yes. :small[有。] |
| FineWeb | Hugging Face (2024) | Common Crawl filtered for quality, 15T tokens. :small[按品質過濾的 Common Crawl，15 兆 token。] | Yes, ODC-By. :small[有。] |
| **FineWeb-Edu** | Hugging Face (2024) | The educational part of FineWeb, picked by a classifier trained on Llama 3 70B's ratings: 1.3T tokens (5.4T with a looser cut). :small[FineWeb 的教育內容，由學了 Llama 3 70B 評分的分類器挑出：1.3 兆 token（放寬標準則 5.4 兆）。] | Yes, ODC-By. **The video uses its `sample-10BT`: 10B tokens, saved as 100 shards of 100M.** :small[有。影片用 sample-10BT：100 億 token，存成 100 個各 1 億 token 的分片。] |
""")
    with st.expander("Datasets since the video, free and paid · :small[影片之後的資料集：免費與付費]"):
        st.markdown("""The video is from June 2024. Checked 2026-12-27 on each dataset's own page. All of these are free to download.
Most are built from Common Crawl, whose terms of use also apply.

| Dataset | Who, when | What it is | Size | Licence |
|---|---|---|---|---|
| [DCLM-baseline 1.0](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) | DataComp-LM, Jun 2024 | Common Crawl filtered by a quality classifier. :small[用品質分類器過濾的 Common Crawl。] | about 4T tokens | CC-BY-4.0 |
| [Common Corpus](https://huggingface.co/datasets/PleIAs/common_corpus) | Pleias, Nov 2024 | Public-domain or openly licensed text in many languages. :small[公有領域或開放授權的多語文本。] | 2.27T tokens | per document |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | Hugging Face, Dec 2024 | FineWeb's pipeline run for 1,000+ languages. :small[把 FineWeb 的流程用在 1,000 多種語言。] | 20 TB, about 5B documents | ODC-By |
| [Common Pile v0.1](https://huggingface.co/common-pile) | EleutherAI and partners, Jun 2025 | Openly licensed and public-domain text from 30 sources. :small[30 個來源的開放授權與公有領域文本。] | 8 TB | per source |
| [Nemotron-CC v2](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2) | NVIDIA, Aug 2025 | English Common Crawl plus synthetic rewrites; its synthetic question-and-answer part is also translated into 15 languages. :small[英文 Common Crawl 加上模型改寫的合成文本；其中合成的問答部分另譯成 15 種語言。] | 3.36T tokens (English web part) | NVIDIA data agreement, for model training only; access is approved by hand and asks for a company and an institutional email :small[NVIDIA 的資料協議，只限訓練模型；申請要人手批核，須填公司和機構電郵] |
| [FinePDFs](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) | Hugging Face, Sep 2025 | Text taken out of PDFs, in 1,733 language-script pairs. :small[從 PDF 取出的文字，涵蓋 1,733 個語言與文字系統的組合。] | about 3T tokens | ODC-By |
| [Dolma 3 mix](https://huggingface.co/datasets/allenai/dolma3_mix-6T-1025-7B) | Ai2, late 2025 | The pretraining mix of Olmo 3 7B, released only to reproduce that model; some PDF texts are now [REMOVED]. For other training, Ai2 points to [dolma3_mix-6T](https://huggingface.co/datasets/allenai/dolma3_mix-6T). :small[Olmo 3 7B 預訓練用的資料組合，只供重現該模型；部分 PDF 文字已標成 [REMOVED]。其他訓練用途，Ai2 建議用 dolma3_mix-6T。] | about 6T tokens | ODC-By |
| [FineTranslations](https://huggingface.co/datasets/HuggingFaceFW/finetranslations) | Hugging Face, Jan 2026 | FineWeb-2 text translated into English. :small[把 FineWeb-2 的文字譯成英文。] | over 1T tokens, 500+ languages | ODC-By |
| [The Stack v3](https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train) | Hugging Face (HuggingFaceCode), 2026 | Source code from GitHub: files with a permissive licence or no licence detected; files with a non-permissive licence are left out. :small[來自 GitHub 的原始碼：收寬鬆授權或偵測不到授權的檔案，排除非寬鬆授權的檔案。] | about 3.6T tokens | ODC-By; each file keeps its own licence |

**Paid data.** Large labs also pay for text they cannot simply crawl. Reported deals: Google pays Reddit about US$60M a year (2024);
OpenAI is to pay News Corp more than US$250M over five years, in cash and credits (2024). Smaller buyers use marketplaces such as [Datarade](https://datarade.ai),
[Opendatabay](https://www.opendatabay.com), [Defined.ai](https://www.defined.ai) and [Troveo](https://www.troveo.ai) (video).
On 15 January 2026 Cloudflare [announced](https://www.cloudflare.com/press/press-releases/2026/cloudflare-strengthens-content-offering-to-ai-companies-with-acquisition-of-human-native/)
that it is acquiring the UK marketplace Human Native. Some listings show a fixed price; others are quoted per deal. Paid data buys a clear licence or a special
domain; a GPT-2-sized run does not need it.""")
        st.caption("影片是 2024 年 6 月的；2026-12-27 逐一查過各資料集的頁面。上表全部免費下載；多數來自 Common Crawl，也要遵守它的使用條款。"
                   "付費資料：大公司會付錢買爬不到的文字。據報導，Google 每年付 Reddit 約 6,000 萬美元（2024），OpenAI 五年內付 News Corp 超過 2.5 億美元，包括現金和額度（2024）。"
                   "較小的買家用資料市集，例如 Datarade、Opendatabay、Defined.ai、Troveo（影片）。Cloudflare 在 2026 年 1 月 15 日宣佈收購英國的市集 Human Native。"
                   "有些列出固定價格，有些按每筆交易報價。付費資料買的是清楚的授權或特定領域；GPT-2 這種規模用不到。")
    chapter(11655, "From documents to shards · 從文件到分片")
    st.markdown("Insert a boundary before each document, check that IDs fit in uint16 before storage, then read batches as long indices. "
                "Reserve the first shard for validation. Each rank moves to the next shard when its own position runs out, "
                "so ranks can switch at different steps.")
    st.caption("文件前加上邊界記號，確認編號能存入 uint16。讀取時轉成 long，保留第一個分片做驗證。"
               "每個程序依自己的位置判斷何時換片，所以各程序換片的步數可能不同。")
    with st.expander("Synthetic IDs and split · :small[人造編號與切分]"):
        st.code(inspect.getsource(s3.example), language="python")

    st.subheader("08 · Validation, sampling and checkpoints")
    st.caption("驗證、取樣與檢查點")
    chapter(12190, "Evaluate on held-out examples · 用保留樣本評估")
    st.markdown("Use eval mode and no gradients on the same held-out batches. Give sampling its own random generator. "
                "A restart also needs the optimizer, step, RNG states and each loader position alongside the model and configuration.")
    st.caption("驗證時停用梯度並固定批次，取樣使用獨立的亂數產生器。若要接續訓練，除了模型與設定，還要保存優化器、步數、亂數狀態與各載入器位置。")
    st.markdown("**When to reset the validation loader · 何時重設驗證載入器.** " + 'Reset the validation loader at the start of every evaluation: at step 0, every 250 steps and at the last step. The video first evaluates every 100 steps and moves to every 250 at 3:39:39, before the long run. `val_loader.reset()` goes back to the start of the validation shard, so every check reads the same 20 batches and two validation losses differ only because the model changed. Without it, each check would read the next 20 batches, and the number would move with the data as well as the model. The training loader is never reset; it keeps moving forward.')
    st.caption('每次評估開始時重設驗證載入器：第 0 步、每 250 步、以及最後一步。影片起初每 100 步評估一次，到 3:39:39、長時間訓練之前改成每 250 步。val_loader.reset() 回到驗證分片的開頭，所以每次都讀同樣的 20 批，兩次驗證損失的差別只來自模型改變。不重設的話，每次會讀下一組 20 批，數字會同時隨資料和模型變動。訓練載入器從不重設，一直往前讀。')
    st.code('if step % 250 == 0 or last_step:        # step 0 included\n    model.eval()\n    val_loader.reset()                   # the same 20 batches every time\n    with torch.no_grad():                # measure only: no backward, no update\n        val_loss = 0.0\n        for _ in range(20):\n            x, y = val_loader.next_batch()\n            logits, loss = model(x.to(device), y.to(device))\n            val_loss += loss.detach() / 20\n    if ddp:\n        dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)   # one number for all GPUs\n    if master_process:\n        log(f"{step} val {val_loss.item():.4f}")         # the video writes log.txt\n    model.train()', language="python")
    st.markdown("""**What the run reports · 訓練時看甚麼.** The final code prints a line per step and writes `log.txt`; the video plots it in Section 4.

| Value · 數值 | When (final code) · 何時 | How it is made · 怎麼算 | What a problem looks like · 出問題時 |
|---|---|---|---|
| `train loss` | every step | Mean over the micro-steps, then averaged across GPUs. :small[先在各微步取平均，再跨 GPU 平均。] | NaN, or a sudden jump. :small[變成 NaN 或突然跳高。] |
| `lr` | every step | `get_lr(step)`: warmup, then cosine decay. :small[暖身後餘弦遞減。] | Not following the schedule. :small[沒有照排程走。] |
| `norm` | every step | Gradient norm returned by `clip_grad_norm_`, before clipping. :small[裁剪前的梯度範數。] | Spikes, or a steady climb. :small[突刺，或持續上升。] |
| `dt (ms)` | every step | Wall time of the step, after `torch.cuda.synchronize()`. :small[等 GPU 做完再計時。] | Slower steps you did not expect. :small[意料之外變慢。] |
| `tok/sec` | every step | B × T × micro-steps × GPUs ÷ dt. :small[每秒處理的 token 數。] | A drop: something else is using the GPU. :small[下降：GPU 被別的工作佔用。] |
| `val loss` | step 0, every 250, last | Reset, 20 batches, no gradients, averaged across GPUs. :small[重設、20 批、不算梯度、跨 GPU 平均。] | Rises while train loss falls: overfitting (a risk over many epochs). :small[訓練損失降、驗證損失升：過度擬合（多個 epoch 時才明顯）。] |
| `HellaSwag` | step 0, every 250, last | Share of questions right, picking the ending with the lowest mean loss (see 09). :small[答對題數的比例；選平均損失最低的結尾（見 09）。] | Stuck near 25%, which is chance. :small[停在 25% 左右，等於亂猜。] |
| `samples` | every 250 (not step 0), last | Text from a fixed prompt, with its own generator. :small[固定開頭生成文字，用獨立的亂數產生器。] | Still garbled late in the run. :small[後段仍然不通。] |
| `checkpoint` | every 5,000, last | Model weights, config, step and val loss. :small[模型權重、設定、步數與驗證損失。] | None: it is for resuming and evaluating later. :small[不是警示，是給之後接續或評估用。] |

**Worth adding to the final code · 值得加進最終程式的**

- Optimizer state, RNG states and loader position in the checkpoint. The video names the first two (3:54:13) and the final code's comment suggests them, but it saves neither; without them a restart is not the same run. :small[檢查點加入優化器狀態、亂數狀態和載入器位置。影片提到前兩項（3:54:13），最終程式的註解也建議，但兩者都沒有存；少了它們，接續訓練就不是同一次訓練。]
- Peak GPU memory, `torch.cuda.max_memory_allocated()`: how close B is to the limit. :small[GPU 記憶體峰值：看 B 離上限還有多遠。]
- MFU, the share of the GPU's peak FLOPS the run uses: about 6 × parameters × tok/sec ÷ peak. nanoGPT prints it. :small[MFU：實際用到 GPU 峰值運算量的比例，約 6 × 參數量 × tok/sec ÷ 峰值。nanoGPT 會印出。]
""")
    st.caption("Local check · 1 block, 8 invented IDs, 4 equal micro-batches per update, 2 held-out batches. No checkpoint is written. "
               "· 本機小實驗只用一個區塊、八個人造 ID，每次更新累積四個小批次，另留兩批驗證，不寫入檢查點。")
    demo = s3.run_example() if st.button("Run 8 CPU updates and score 4 endings · 執行八步並評分", key="s3_run") else None
    if demo:
        history = pd.DataFrame(demo["rows"])
        st.line_chart(history, x="step", y=["loss", "validation"], height=210)
        st.dataframe(history, hide_index=True)
        st.caption(f"Before each update · 更新前讀值　|　final validation · 最後驗證 {demo['after']:.6f}　|　sample ID · 取樣 {demo['sample']}")
    st.subheader("09 · HellaSwag scoring")
    st.caption("結尾評分")
    chapter(12503, "Score continuations, then launch · 評估後才開始長訓練")
    st.markdown("Shift the targets and mask together. Sum cross-entropy only on each ending, divide by its token count and pick the smallest mean. "
                "Across ranks add correct and total counts before dividing.")
    st.caption("答案和遮罩一起平移。只計結尾 token 的平均交叉熵，選最低者。跨程序先加總答對題數及總題數，再求準確率。")
    st.code(inspect.getsource(s3.ending_losses), language="python")
    if demo:
        st.dataframe(pd.DataFrame({"option": list("ABCD"), "ending IDs": [str(e) for e in demo["endings"]],
                                   "ending NLL": demo["scores"]}), hide_index=True)
        st.caption(f"Lowest mean loss · 平均損失最低的選項 {'ABCD'[demo['scores'].index(min(demo['scores']))]}")
    st.caption("Step 08 runs this scoring rule on invented endings. No benchmark accuracy or long run is claimed. "
               "· 第八步以人造結尾驗算評分規則。尚未量測正式準確率或執行長訓練。")

with t_results:
    st.header("Section 4 · Results in the morning")
    st.caption("第四節 · 早上的結果")
    st.markdown("In the video's order (3:43:05 – 4:01:26): **10** the run and the comparison → **11** checkpoints → "
                "**12** llm.c and the summary, then **13** the errata Karpathy published after the video. Previous: **8 · Data and evaluation**.")
    st.caption("依影片順序（3:43:05 – 4:01:26）：10 訓練結果與比較 → 11 檢查點 → 12 llm.c 與總結，最後是 13 影片之後公佈的勘誤。上一個分頁：8 · 資料與評估。")
    shape_box({"s4"}, "every reshape in this tab · 本頁的每個形狀")

    st.subheader("10 · The run and the comparison")
    st.caption("訓練結果與比較")
    chapter(13385, "One epoch, then four · 一個 epoch，然後四個")
    st.markdown("One epoch of the 10B-token sample is 19,073 steps, about two hours on 8 A100s. Every 250 steps the log gets a validation "
                "loss and a HellaSwag score, and `play.ipynb` plots them against OpenAI's models. Overnight he ran four epochs, about 40B tokens.")
    st.caption("10B token 樣本跑一個 epoch 是 19,073 步，在 8 張 A100 上約兩小時。每 250 步紀錄驗證損失和 HellaSwag 分數，"
               "play.ipynb 把它們和 OpenAI 的模型畫在一起。他晚上再跑了四個 epoch，約 400 億 token。")
    st.markdown(f"""
| Model · 模型 | Trained on · 訓練資料 | Validation loss on FineWeb-Edu · 驗證損失 | HellaSwag · 準確率 |
|---|---|---|---|
| OpenAI GPT-2 124M | WebText, about 100B tokens by his estimate :small[WebText，他估計約 1,000 億 token] | 3.2924 | 0.2945 |
| OpenAI GPT-3 Small | 300B tokens | not released :small[權重未公開] | 0.337 |
| This run, 1 epoch · :small[本次，一個 epoch] | 10B tokens | below 3.2924 :small[低於] | above 0.2945 :small[高於] |
| This run, 4 epochs · :small[本次，四個 epoch] | 40B tokens | not compared in the video :small[影片沒有比較] | almost 0.337 :small[接近] |

The OpenAI numbers are the baselines in [`play.ipynb`]({B}/blob/master/play.ipynb); the run's are as the video describes them.
""")
    st.caption("OpenAI 的數字取自 play.ipynb 的基準值；本次訓練的結果依影片的描述。")
    st.markdown("**Why it is not a fair race · 為甚麼這不是公平的比較**\n\n"
                "- The validation loss is on FineWeb-Edu's split, text GPT-2 never trained on. :small[驗證損失用 FineWeb-Edu 的資料，GPT-2 沒有用它訓練。]\n"
                "- FineWeb-Edu is English with little code or maths; GPT-2's wider mix may have spent capacity on other text. :small[FineWeb-Edu 是英文、少程式和數學；GPT-2 的資料較廣，可能把容量分給其他文字。]\n"
                "- HellaSwag is five years old; parts of it may be in today's web data. :small[HellaSwag 已有五年，部分內容可能已在今天的網路資料裡。]\n"
                "- The loss wobbles in a repeating pattern, likely because the documents are not shuffled. Shuffle the documents and permute the shards each epoch. "
                ":small[損失有週期性的起伏，可能因為文件沒有洗牌。每個 epoch 應打亂文件和分片的順序。]\n"
                "- His other notes: others found a maximum learning rate about 3× higher still works, and a run faithful to GPT-3 uses T = 2048 with B = 32. "
                ":small[其他提示：有人發現最大學習率高約 3 倍仍可行；要忠於 GPT-3，用 T = 2048、B = 32。]")
    st.code('''streams = {}                                 # one dict per stream: train, val, hella
for line in open("log.txt"):
    step, stream, value = line.split()       # each line: <step> <stream> <value>
    streams.setdefault(stream, {})[int(step)] = float(value)''', language="python")

    st.subheader("11 · Checkpoints")
    st.caption("檢查點")
    chapter(14036, "Save the model every 5,000 steps · 每 5,000 步存模型")
    st.markdown("Rank 0 saves every 5,000 steps and at the last step: the model's `state_dict`, its config, the step and the validation loss. "
                "That is enough to evaluate or sample later. To resume training exactly, also save the optimizer's state (AdamW's m and v), "
                "the random-number states and each loader's position. See **8 · Data and evaluation**, step 08.")
    st.caption("rank 0 每 5,000 步及最後一步存檔：模型的 state_dict、設定、步數和驗證損失，足以之後評估或取樣。"
               "要完全接續訓練，還要存優化器狀態（AdamW 的 m 和 v）、亂數狀態和各載入器的位置。見第八個分頁第 08 步。")

    st.subheader("12 · llm.c and the summary")
    st.caption("llm.c 與總結")
    chapter(14181, "The same training in C and CUDA · 用 C 和 CUDA 做同樣的訓練")
    st.markdown("[llm.c](https://github.com/karpathy/llm.c) trains the same GPT-2 and GPT-3 in raw C and CUDA, with a PyTorch file as its reference. "
                "Side by side, each on one GPU, it runs at about 223,000 tokens a second against PyTorch's 185,000 and prints the same losses and norms.")
    st.caption("llm.c 用純 C 和 CUDA 訓練同樣的 GPT-2 和 GPT-3，以一個 PyTorch 檔作參照。兩者並排各用一張 GPU：每秒約 223,000 token，PyTorch 是 185,000，印出的損失和範數相同。")
    chapter(14379, "Summary · 總結")
    st.markdown(f"The run matches OpenAI's 124M checkpoints to a large extent. The code is in [build-nanogpt]({B}), one commit per step of the video; "
                "questions go to its Discussions tab.")
    st.caption("這次訓練大致追上 OpenAI 的 124M 模型。程式在 build-nanogpt，影片每一步一個 commit；問題可到它的 Discussions 分頁。")

    st.subheader("13 · Errata after the video")
    st.caption("影片之後的勘誤")
    st.markdown(f"""Four fixes in the repository's [README]({B}#errata), each a small commit. :small[儲存庫 README 列出四項修正，各是一個小 commit。]

| Erratum · 勘誤 | Fix · 修正 | In this app · 本程式 |
|---|---|---|
| The attention mask buffer was left in after the switch to flash attention. :small[換成 flash attention 後忘了刪除遮罩緩衝區。] | Deleted ([15bba07]({B}/commit/15bba07)). | Not affected: our model computes attention by hand and needs the mask; `flash_attention.py` has none. :small[不受影響：我們的模型手算 attention，需要遮罩。] |
| Older PyTorch may have trouble turning uint16 into long. :small[舊版 PyTorch 把 uint16 直接轉成 long 時可能出問題。] | Convert to int32 in numpy first ([12c1ea8]({B}/commit/12c1ea8)). | Not affected: the loader converts in numpy before making a tensor. :small[不受影響：先用 numpy 轉換。] |
| `torch.autocast` wants the device type (`cuda`), not a device (`cuda:3`). :small[autocast 要的是裝置類型，不是裝置。] | Pass `device_type` ([41af0d1]({B}/commit/41af0d1)). | Not affected: the app passes `cpu`, `mps` or `cuda`. :small[不受影響。] |
| `require_backward_grad_sync` is read in the forward pass too. :small[這個旗標在 forward 也會讀。] | Set it before the forward ([f6d194b]({B}/commit/f6d194b)). | Explained and tested in **7 · Data parallel (DDP)**. :small[見第七個分頁。] |
""")


# ---------------------------------------------------------------------------------------------------- Recipe
def recipe_for_display(markdown):
    """The generated recipe pairs each English instruction with a translation after a hard break."""
    lines = markdown.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("#") and " · " in line:
            title, translation = line.rsplit(" · ", 1)
            lines[i] = title + "\n\n:small[" + translation + "]"
        elif line.startswith("**") and " · " in line.split("**")[1]:
            _, heading, body = line.split("**", 2)
            label, translation = heading.split(" · ", 1)
            lines[i] = f"**{label}** :small[{translation}]{body}"
        elif line.startswith("|"):
            cells = line.split("|")
            for j, cell in enumerate(cells):
                if " · " in cell:
                    label, translation = cell.strip().split(" · ", 1)
                    cells[j] = f" {label} · :small[{translation}] "
            lines[i] = "|".join(cells)
        elif i and (lines[i-1].endswith("\\") or line.startswith("每一步")):
            lines[i] = f":small[{line}]"
    return "\n".join(lines)


with t_recipe:  # the whole video as steps to repeat, each with its check; written by the study page's build_recipe.py
    st.markdown(recipe_for_display((HERE / "RECIPE.md").read_text()))

# ---------------------------------------------------------------------------------------------------- Study notes
with t_notes:
    st.subheader("Study notes")
    st.caption("學習筆記")
    st.markdown("### Weight decay")
    st.caption("權重衰減")
    chapter(8936, "Why decay weights? · 為甚麼要衰減權重？")
    st.markdown("Weight decay is a regularizer. It gently pulls selected weights toward zero to discourage large values. "
                "AdamW applies this separately from its gradient update, which can still move a weight away from zero.")
    st.caption("權重衰減是一種正則化方法，會把選定的權重往零拉一點，抑制權重過度增長。"
                "AdamW 分開計算衰減與梯度更新，兩者合起來仍可能使權重的絕對值變大。")
    decay_demo = s3.decay_example()
    st.code("w *= 1 - lr * weight_decay  # decay term only", language="python")
    st.markdown(f"**One CPU step** · :small[一次 CPU 更新]  "
                f"{decay_demo['lr']:g} × {decay_demo['wd']:g} = "
                f"**{decay_demo['lr'] * decay_demo['wd']:.3%}**")
    st.markdown(f"""
| Parameter · :small[參數] | Gradient · :small[梯度] | Before · :small[更新前] | After · :small[更新後] |
|---|---|---:|---:|
| Matrix · :small[矩陣元素] | 0 | 1 | {decay_demo['matrix']:.6f} |
| Bias · :small[偏置] | 0 | 1 | {decay_demo['bias']:.6f} |
| Matrix · :small[矩陣元素] | `None` | 1 | {decay_demo['skipped']:.6f} |
""")
    st.caption("Fresh optimizer at the peak learning rate. A zero gradient isolates decay here. PyTorch skips a parameter with no gradient. "
               "· 此例用全新的優化器，固定在峰值學習率。零梯度讓我們單看衰減效果，沒有梯度的參數則會被跳過。")
    chapter(9014, "Parameter groups · 參數分組")
    st.markdown("In this GPT, tensors with `p.dim() >= 2` include projection matrices and embeddings. The shared embedding counts once. "
                "Biases and LayerNorm scales are vectors and receive zero decay. See **6 · Training settings**, step 04.")
    st.caption("這個 GPT 對投影矩陣與嵌入表套用衰減，共用的嵌入表只算一次。偏置與 LayerNorm 的縮放參數是一維向量，"
                "衰減係數設為零。分組程式見第六個分頁第 04 步。")
    st.markdown("### Sampling has its own random generator")
    st.caption("取樣用自己的亂數產生器")
    chapter(12402, "Sampling has its own random generator · 取樣用自己的亂數產生器")
    st.markdown('A generator makes a fixed stream of random numbers from a seed; the same seed gives the same stream. By default PyTorch has one global generator, and training draws from it (for example to initialize weights).')
    st.caption('generator 從一個 seed 產生一串固定的隨機數，同一個 seed 一定得到同一串。PyTorch 預設只有一個全域 generator，訓練要用隨機數時（例如初始化權重）就從它抽。')
    st.markdown('Sampling also draws random numbers: `torch.multinomial` picks each next token. If it used the global generator, every sample would use up numbers that training would otherwise get, so sampling more or less often would change the training run. A separate `sample_rng` keeps the two streams apart. In this script training draws few random numbers after initialization, so it is mostly a safeguard.')
    st.caption('取樣也要抽隨機數：torch.multinomial 決定下一個 token。若用全域 generator，每次取樣都會用掉訓練本來會拿到的數，取樣次數一變，訓練也跟著變。另設 sample_rng 把兩串分開。這個程式在初始化之後很少用到隨機數，所以主要是保護措施。')
    st.markdown('It is created and seeded again at every sampling step, so each sampling step uses the same random numbers and the samples change only because the model changed (the same idea as `val_loader.reset()`). The seed is `42 + ddp_rank`, so the GPUs print different samples.')
    st.caption('每次取樣都重新建立並用同一個 seed，所以每次取樣的隨機數都一樣，樣本的差別只來自模型（和 val_loader.reset() 同一個道理）。seed 是 42 + ddp_rank，所以各 GPU 印出不同的樣本。')
    st.code("sample_rng = torch.Generator(device=device)      # its own stream, apart from training's\nsample_rng.manual_seed(42 + ddp_rank)             # same start every time; differs per GPU\nix = torch.multinomial(topk_probs, 1, generator=sample_rng)", language="python")
    st.markdown("### Why torch.compile was turned off")
    st.caption("為甚麼關掉 torch.compile")
    chapter(12449, "Why torch.compile was turned off · 為甚麼關掉 torch.compile")
    st.markdown('**What the video says.** At 3:27:29 sampling works only without `torch.compile`; compiled, it fails with an error he does not show, so for now he turns sampling off and keeps compile. At 3:38:45 the final code adds `use_compile`, off by default, because compile also breaks the HellaSwag evaluation; sampling and HellaSwag run only when it is off (3:39:53), and the run is slower. The validation loss, at the training shape, runs either way.')
    st.caption('影片：3:27:29 時，取樣只能在不編譯時跑；編譯後會出錯（錯誤訊息沒有展示），所以他暫時關掉取樣、保留編譯。3:38:45 時最終程式加入 use_compile，預設關閉，因為編譯也令 HellaSwag 評估出錯；只有關掉編譯時才跑取樣和 HellaSwag（3:39:53），訓練因此變慢。和訓練同形狀的驗證損失，開不開編譯都能跑。')
    chapter(13125, "use_compile, off by default · use_compile 預設關閉")
    st.markdown('**The released code, checked 2026-12-27.** Not fixed. [`train_gpt2.py`](https://github.com/karpathy/build-nanogpt/blob/master/train_gpt2.py) still has `use_compile = False  # ... TODO fix`, and sampling and HellaSwag still skip when it is on. The file last changed on 2024-06-17. Commit [`4a63e6a`](https://github.com/karpathy/build-nanogpt/commit/4a63e6a) says he was not sure why it failed.')
    st.caption('已發佈的程式（2026-12-27 查）：沒有修好。train_gpt2.py 仍是 use_compile = False（註解寫 TODO fix），開了編譯就跳過取樣和 HellaSwag。這個檔最後一次修改是 2024-06-17。提交 4a63e6a 說他不確定為甚麼會出錯。')
    st.markdown("**What others found.** Issues and pull requests on the repository, none merged: pad sampling and HellaSwag inputs to the training shape ([#78](https://github.com/karpathy/build-nanogpt/pull/78)); call the model without the DDP wrapper ([#56](https://github.com/karpathy/build-nanogpt/issues/56)); evaluate on rank 0 only and compile with `dynamic=True` ([#99](https://github.com/karpathy/build-nanogpt/pull/99)).")
    st.caption('其他人的發現（儲存庫上未合併的 issue 和 PR）：把輸入補到訓練時的形狀（#78）；呼叫不經 DDP 包裝的模型（#56）；只在 rank 0 評估並用 dynamic=True 編譯（#99）。')
    st.markdown('**Our test, on this Mac.** CPU, PyTorch 2.1.2, a tiny GPT, 2 processes over gloo, compiled then wrapped in DDP as in the video. Training, validation at the training shape and sampling at new lengths all ran, with the DDP optimizer on or off; an input longer than the model allows failed, as it should. Without DDP, compile built one extra graph for all sampling lengths, and compiled and uncompiled outputs agreed to 1.5e-7. So we could not reproduce it here, and the cause is unknown. We did not test CUDA or the PyTorch of mid-2024.')
    st.caption('我們在這台 Mac 的測試：CPU、PyTorch 2.1.2、小型 GPT、兩個程序走 gloo，照影片先編譯再包 DDP。訓練、同形狀的驗證、不同長度的取樣都正常，DDP optimizer 開或關都一樣；超過模型長度的輸入如預期出錯。不用 DDP 時，編譯只多建一個圖就涵蓋所有取樣長度，編譯與未編譯的輸出相差 1.5e-7。所以在這裡重現不了，原因未明。我們沒有在 CUDA 或 2024 年中的 PyTorch 上測試。')
    st.markdown('**Our guess.** What broke were the calls with shapes training never used (sampling grows one token at a time; HellaSwag endings vary in length), made through the compiled model inside DDP under `torch.no_grad()`. Each new shape makes torch.compile build a new graph, and with DDP that goes through its DDP optimizer. This is only a guess: we could not reproduce the failure, so its cause is unknown. Validation used the training shape and kept working.')
    st.caption('我們的推測：出錯的是訓練從沒用過的形狀（取樣每次長一個 token；HellaSwag 結尾長短不一），又是在 torch.no_grad() 下經過 DDP 包裝的編譯模型。新形狀令 torch.compile 重建圖，有 DDP 時要經過它的 DDP optimizer。這只是推測：我們重現不了，原因未明。驗證用訓練的形狀，所以沒事。')
    st.markdown('**How to avoid it.** Keep a handle on the uncompiled model and use it for evaluation and sampling. It shares the same weights, so nothing has to be copied. Training stays compiled; sampling and HellaSwag are a small part of the run, so running them uncompiled costs little.')
    st.caption('避免方法：保留一個未編譯的模型給評估和取樣用。它和編譯版共用同一份權重，不必複製。訓練照樣編譯；取樣和 HellaSwag 只佔一小部分時間，不編譯也花不了多少。')
    st.code('model.to(device)\neager_model = model                      # never compiled; the same weights as below\nif use_compile:\n    model = torch.compile(model)         # training uses this one\nif ddp:\n    model = DDP(model, device_ids=[ddp_local_rank])\n...\nwith torch.no_grad():                    # evaluation and sampling: other shapes\n    logits, loss = eager_model(xgen)     # not model(xgen)', language="python")
    st.markdown("""
| Step | Note | 筆記 |
|---|---|---|
| What 124M counts | Five settings fix the size: 12 layers, 12 heads, 768 channels, 50,257 tokens, 1,024 positions. Counted once, the shared wte/lm_head tensor makes 124,439,808. The paper's 117M is wrong. | :small[五個設定決定大小；共用的 wte/lm_head 只數一次，共 124,439,808。論文的 117M 是錯的。] |
| Learned positions | GPT-2 learns a 1024 × 768 position table. Trained columns are no bigger than their starting noise, but neighbouring positions now move together: wave-like, jagged. | :small[GPT-2 學一張 1024 × 768 的位置表。訓練後的列不比起始雜訊大，但相鄰位置一起變化：像波，呈鋸齒。] |
| Decoder only, pre-norm | No encoder, no cross-attention. LayerNorm before attention and the MLP, plus ln_f before lm_head, keeps the residual stream clean for the gradient. | :small[沒有 encoder 和 cross-attention。LayerNorm 放在 attention 和 MLP 之前，lm_head 前再加 ln_f，令殘差流對梯度保持乾淨。] |
| MLP and GELU | 768 → 3072 → 768 with GELU's tanh form, a historical choice kept for exactness. GELU keeps a slope below zero; ReLU does not. | :small[768 → 3072 → 768，用 tanh 版 GELU（歷史遺留，為求一致而保留）。GELU 在零以下仍有斜率，ReLU 沒有。] |
| All heads at once | c_attn makes q, k, v for all heads; heads become a batch dimension; the transpose back is the concatenation. Against Build GPT's module per head: the same output and parameters, but 4 matrix multiplications instead of 61 and one mask instead of 12. | :small[c_attn 一次算出所有頭的 q、k、v；頭變成批次維度；轉置回去就是拼接。與 Build GPT 每頭一個模組相比：輸出和參數相同，但矩陣乘法由 61 次減到 4 次，遮罩由 12 份減到 1 份。] |
| Loading by name | Same names as Hugging Face; four Conv1D weight kinds per block are transposed. Our logits then match Hugging Face's. | :small[名字與 Hugging Face 相同；每個 block 四種 Conv1D 權重要轉置。之後我們的 logits 與 Hugging Face 一致。] |
| Top-k sampling | Keep the 50 most likely next tokens, renormalise, draw one, append, repeat. | :small[保留最可能的 50 個 token，重新正規化，抽一個，接上，重複。] |
| Batches | From B·T + 1 tokens: x is all but the last, y all but the first. | :small[由 B·T + 1 個 token：x 去掉最後一個，y 去掉第一個。] |
| Loss at the start | About ln 50257 ≈ 10.82: the random model is unsure, not confidently wrong. Overfitting one batch proves the loop can learn. | :small[約 ln 50257 ≈ 10.82：隨機模型是不確定，不是自信地錯。過擬合一個批次證明迴圈學得到東西。] |
| Weight tying | wte and lm_head are one tensor: about 31% fewer parameters, the same arithmetic. | :small[wte 與 lm_head 是同一個張量：參數少約 31%，計算不變。] |
| Initialisation | std 0.02; the two c_proj layers per block get 0.02 / √24 because each block adds to the stream twice. | :small[標準差 0.02；每個 block 的兩個 c_proj 用 0.02 / √24，因為每個 block 向殘差流加兩次。] |
""")
    st.markdown("**Your questions**")
    st.caption("你的問題")
    st.markdown(f"""
**1. Is 768 a setting we choose? I don't design it in the tokenization step, right?** ([video 6:47]({VIDEO}&t=407s))
Right. 768 (`n_embd`) is the model's width, chosen when the model is designed. The tokenizer only fixes how many rows `wte` has:
one per token, 50,257. The proof is in the Target tab: all four GPT-2 sizes share one tokenizer, yet their widths are 768, 1024, 1280
and 1600. The width's only constraints come from inside the model: it must split evenly into the heads (768 = 12 × 64), and
`wpe` must have the same width, because the two vectors are added.
:small[對。768（`n_embd`）是模型的寬度，設計模型時決定；分詞器只決定 `wte` 有多少行：每個 token 一行，共 50,257 行。證據在目標分頁：]
:small[GPT-2 四個大小用同一個分詞器，寬度卻分別是 768、1024、1280、1600。寬度只受模型內部限制：要能平均分給各個頭（768 = 12 × 64），]
:small[而且 `wpe` 要同樣寬，因為兩個向量要相加。]

**2. So 1024 is the context size: at most 1,024 tokens, each position with its own 768-number vector?** ([video 7:10]({VIDEO}&t=430s))
Yes. `block_size` = 1024, so `wpe` has one row per position, 0 to 1023, and the model reads at most 1,024 tokens at once
(`forward()` stops a longer input with an assert). Each row is 768 wide, like a token's vector, because the model adds them:
`x = wte(idx) + wpe(pos)`.
:small[對。`block_size` = 1024，所以 `wpe` 每個位置一行（0 到 1023），模型一次最多讀 1,024 個 token（更長的輸入會被 `forward()` 的]
:small[assert 擋下）。每行 768 寬，和 token 的向量一樣，因為模型把兩者相加：`x = wte(idx) + wpe(pos)`。]

**3. Positions get large, so sine and cosine spread them into many dimensions, giving each absolute position a unique vector?**
([video 10:21]({VIDEO}&t=621s))
Half right. That is the 2017 Transformer's design. Instead of a raw number like 1000 (unbounded, and on a different scale from the
token vectors), each position becomes 768 bounded values from sine and cosine waves of different frequencies: unique for every position,
and the mix of frequencies also makes the offset between two positions easy to read. **GPT-2 does not use sine or cosine.** Its `wpe`
is an ordinary learned table, 1024 × 768, that starts as random noise and is trained like every other weight. What Karpathy shows
from 7:56 is that the trained table turns wave-like on its own: the neighbour correlation in the Target tab measures that.
:small[一半對。那是 2017 年 Transformer 的做法：不直接用 1000 這種原始數字（沒有上限，尺度也和 token 向量不同），而是把每個位置變成]
:small[768 個由不同頻率的正弦、餘弦波得出的有界數值：每個位置都獨一無二，多種頻率也令兩個位置的距離容易讀出。**GPT-2 不用正弦或餘弦。**]
:small[它的 `wpe` 是一張普通的、學出來的表（1024 × 768），由隨機雜訊開始，像其他權重一樣訓練。Karpathy 由 7:56 起展示的是：訓練後的表]
:small[自己變得像波；目標分頁的「相鄰相關」量度的正是這一點。]

**4. Did GPT-2 move the Add & Norm layer to before the block?** ([video 14:29]({VIDEO}&t=869s))
Close, with two corrections. Only the Norm moves; the Add stays after each sublayer. And it moves inside the block, to the input of each of
its two sublayers: `ln_1` before attention, `ln_2` before the MLP, so a block computes `x = x + attn(ln_1(x))`, then `x = x + mlp(ln_2(x))`.
Separately, one extra LayerNorm, `ln_f`, comes after the last block. (Model tab, first section.)
:small[接近，但有兩點要更正。搬走的只是 Norm，Add 仍在每個子層之後；而且它搬到 block 之內、兩個子層各自的輸入處：注意力前是 `ln_1`，]
:small[MLP 前是 `ln_2`。另外，最後一個 block 之後多加一個 LayerNorm：`ln_f`。（模型分頁第一部分。）]

**5. Along the residual path the gradient does not change, right?** ([video 18:45]({VIDEO}&t=1125s))
Right, along the path itself: an addition passes its gradient to both inputs unchanged, so GPT-2's top gradient reaches every block's input and
the embeddings as the very same vector (Model tab: measure it with the branches cut). The blocks add their own terms on the side; at
initialisation those are large, but they never replace the straight copy.
:small[對，沿著路徑本身是這樣：加法把梯度原樣交給兩個輸入，所以 GPT-2 頂部的梯度以完全相同的向量到達每一層。各 block 在旁邊加上自己的一項，]
:small[初始化時很大，但從不取代直接複製下來的那一份。]

**6. Attention is like thinking, and the MLP like mapping?** ([video 19:47]({VIDEO}&t=1187s))
One swap. Attention is the communication: tokens exchange information, a weighted sum over earlier positions, the reduce. The MLP is where each
token thinks on its own, and since it works on every position separately, it is the map. "Thinking" and "map" both belong to the MLP.
:small[要對調一處：注意力是溝通（reduce）；MLP 才是每個 token 獨自思考的地方，而且它是 map。「思考」和「map」都屬於 MLP。]

**7. The settings: `block_size` 1,024 is the context, `vocab_size` the number of tokens, 12 layers with 12 heads in each, so 12 × 12 = 144 heads, and `n_embd` 768 the width?** ([video 28:13]({VIDEO}&t=1693s))
All correct, including the 144. Each layer's 12 heads have their own weights, each 768 / 12 = 64 wide. `n_head` adds no parameters: it splits the same
768-wide matrices into 12 slices, so changing it leaves the count unchanged (Target tab).
:small[全對，包括 144。每層的 12 個頭各有自己的權重，每個頭寬 64。`n_head` 不增加參數：它只是把同一組矩陣切成 12 份。]

**8. What is copying from Hugging Face, matching the names and transposing some weights for?** ([video 29:24]({VIDEO}&t=1764s))
To prove our own class is right: load OpenAI's trained weights into it, and if every tensor lands in the right place, our logits match Hugging Face's and
the samples read like English (Model tab: load the weights by name). Three moves: copy each of the 149 named weights by its name (which is why our names copy
Hugging Face's), skip the mask buffers such as `attn.bias`, and transpose 48 tensors, because OpenAI's TensorFlow `Conv1D` stores a weight as (in, out)
where PyTorch's `nn.Linear` stores (out, in).
:small[為了證明我們的類別寫對了：載入 OpenAI 的權重後，logits 與 Hugging Face 的一致、生成的文字通順。三個動作：按名字複製 149 個權重、跳過遮罩 buffer、]
:small[轉置 48 個張量（`Conv1D` 存 (輸入, 輸出)，`nn.Linear` 存 (輸出, 輸入)）。]

**9. 768 is the width; what is 3,072?** ([video 20:51]({VIDEO}&t=1251s))
The width inside the MLP: `c_fc` widens each 768-number vector to 4 × 768 = 3,072, GELU acts there, and `c_proj` brings it back to 768. The factor 4
comes from the 2017 Transformer (512 → 2,048 → 512). So OpenAI stores `c_fc` as (768, 3072), in-by-out, while our `nn.Linear(768, 3072).weight` is
(3072, 768): one of the four kinds of weight that get `.t()` before copying.
:small[MLP 內部的寬度：`c_fc` 把 768 加寬到 4 × 768 = 3,072，做 GELU，再由 `c_proj` 收回 768。4 倍來自 2017 年的 Transformer。所以 `c_fc` 要先轉置才能複製。]

**10. `forward` creates the model and is the GPT-2 architecture? The input is (B, T), and the output has one more dimension: an index, or the context size?** ([video 31:08]({VIDEO}&t=1868s))
Two corrections. `forward` creates nothing: `GPT(config)`, or `from_pretrained`, runs `__init__` once, and that builds every part (`wte`, `wpe`, the 12 blocks,
`ln_f`, `lm_head`). `forward` is the route the data takes through them; `model(idx)` runs it. `__init__` is the parts, `forward` the wiring. And the extra
dimension is the vocabulary. The input `idx` is (B, T) token ids, T at most 1,024; T is the context and stays T. The output `logits` is (B, T, 50,257): at every
position, one score for every possible next token, which a softmax turns into probabilities. Each position predicts its own next token, so one forward pass
gives B × T predictions; `idx` (5, 8) gives logits (5, 8, 50,257).
:small[有兩點要更正。`forward` 不建立任何東西：`__init__` 造好所有部件，`forward` 是數據流過它們的路線；`__init__` 是零件，`forward` 是接線。多出來的維度是詞彙表：]
:small[`logits` 是 (B, T, 50,257)，每個位置對每一個可能的下一個 token 給一個分數；T 是上下文，輸出時仍是 T。每個位置都預測自己的下一個 token。]

**11. Karpathy takes the first 24 GPT-2 tokens and views them as 4 × 6, then makes the labels in the same shape. Is the 4 the channels, and why the same shape?** ([video 48:39]({VIDEO}&t=2919s))
The 4 is B, the batch: 4 independent rows; the 6 is T, the positions in each row. C, the channels, appears only after `wte` (each token becomes 768 numbers:
(4, 6, 768)). `.view(4, 6)` copies nothing; it reads every 6 tokens as a row. The labels have x's shape because `forward` predicts at every cell, so every
cell needs an answer: the next token in the text. Load B·T + 1 = 25 tokens so the last cell has one too; `x = buf[:-1]` and `y = buf[1:]`, both `.view(4, 6)`.
y is the text shifted left by one, made from the same buffer at the same time, and `y[b, t]` is the answer for `x[b, t]`: x[0, 2] is `:` and y[0, 2] is the
newline, 198. One 4 × 6 batch is 24 predictions against 24 answers.
:small[4 是 B（批次，4 條獨立的行），6 是 T（每行的位置數）；C（channel）要經過 `wte` 才出現。每一格都作預測，所以每一格都要答案：文字裡的下一個 token。]
:small[多載入一個（25 個），`x = buf[:-1]`、`y = buf[1:]`，同時由同一個 buffer 得到；`y[b, t]` 就是 `x[b, t]` 的答案。]

**12. Too many batches cut the sentences, because attention works only inside each batch: 4 batches, 4 separate attention pools?** ([video 48:25]({VIDEO}&t=2905s))
Right about the pools, but it is 1 batch of 4 rows. The rows never see each other: change every token of row 0 and the other rows' logits move by 0, while
row 0's own move by 2.56 (the control). So a row boundary does cut the text: row 1 starts at " proceed" without "Before we". But the number of rows, B, shortens
nothing; the row length, T, limits the context, and the loader still uses all 338,025 tokens (every 2,640 batches of 4 × 32). With the tokens per batch fixed,
more rows would mean shorter rows, which is why GPT-2 keeps T at the full 1,024 (about 3,380 characters here) and lets B change with memory: for 4,096 tokens,
4 × 1,024 learns longer passages than 64 × 64. Each row also trains every context length from 1 to T, as generation needs.
:small[「各自分開的池」說對了，但這是 1 個批次、4 行：行與行互相看不見，所以行邊界確實切斷文字。可是限制上下文的是行長 T，不是行數 B；數據也沒有變少。]
:small[所以 GPT-2 把 T 定在 1,024，調整的是 B：同樣 4,096 個 token，4 × 1,024 學得到比 64 × 64 更長的段落。]

**13. At some step the batches are joined into one longer dense layer, for the feed-forward or the gradient, so the links are not cut?** ([video 52:53]({VIDEO}&t=3173s))
No: the rows are never joined back into one context. They meet in two places. The loss: `logits.view(-1, 50257)` turns (4, 6, 50,257) into (24, 50,257),
which only lines 24 predictions up against 24 answers (row b·6 + t is `logits[b, t]`); the MLP likewise applies one set of weights to each token on its own.
The gradient: all rows share the weights, so their corrections add up. The batch's gradient equals the average of the 4 rows' own gradients to 6.0e-08,
while row 0's alone is off by 5.7e-02 (block 0's `c_fc`). Like 4 students writing in separate rooms (no shared context) whose corrections the teacher averages
into one update of the same textbook (shared weights). What each row learns is kept in the weights; only the text before a row's first token is lost.
:small[不是：行與行從不會接回同一個上下文。它們只在兩處交會：損失（把 24 個預測排好對著 24 個答案，取平均）和梯度（共用權重，整批梯度 = 4 行梯度的平均）。]
:small[好比 4 個學生在不同房間考試（沒有共享上下文），老師把批改平均後更新同一本課本（共享權重）。]

**14. Karpathy uses AdamW as a black box. How does it compare with Adam and with the basic SGD in the optimisation process?** ([video 56:42]({VIDEO}&t=3402s), around 57:04; the Train tab's SGD, Adam and AdamW valley)
All three turn the gradient into a step; they differ in how. SGD steps lr × the gradient, so one learning rate has to suit the steepest and the flattest
weight at once. Adam keeps two running averages per weight, m (the direction, like momentum) and v (the average squared gradient; √v is its typical size),
and steps lr·m̂/√v̂, about lr for every weight. AdamW is Adam with the weight decay taken out of that division, so the decay term alone removes a fraction lr·wd of each selected weight per step.
In Adam the decay is added to the gradient and divided by √v̂ too, so on each step weights with big gradients barely decay. On the valley, after 100 steps
with no decay, SGD's flat weight is at 0.54 and Adam's at 2.99 (the target is 3); with wd 0.1, Adam ends at (0.48, 1.93), near the L2 minimum that SGD also reaches, and AdamW at (2.42, 1.81):
it pulls the flat weight less and the steep weight more.
The price is m and v: two more numbers per weight, about 1 GB for the 124M model in float32.
:small[三者都把梯度變成一步。SGD 每步走 lr × 梯度，一個學習率要同時遷就最陡和最平的權重。Adam 為每個權重保留 m（方向）和 v（梯度平方的平均），每步走 lr·m̂/√v̂，約 lr。]
:small[AdamW 把權重衰減從 √v̂ 的除法裡拿出來，衰減項每步把選定的權重往零拉回 lr·wd 的比例。Adam 的衰減則加進梯度，再由動量與平方梯度的平均值調整。代價是 m 和 v：124M 模型多約 1 GB。]

**15. Is the loop after the optimizer a real training loop? 50 times: zero the gradients, feed the data and labels to get the logits and the loss, backward on the loss, then the optimizer's step?** ([video 56:42]({VIDEO}&t=3402s))
Yes, that is the order, and those four lines are the core of every training run in the video. Zero first because `loss.backward()` adds into `.grad`.
But this loop is not yet training: x and y never change, so 50 steps only memorise one batch (10.96 → 0.36 here): the overfit test. Real training changes one line,
`x, y = loader.next_batch()` inside the loop; Section 3 adds the learning-rate schedule, clipping and accumulation around the same four lines.
:small[對，順序就是這樣。但 x、y 從不改變，50 步只是背熟一個批次（過擬合測試）；真正訓練只要在迴圈內改成 `x, y = loader.next_batch()`。]

**16. `buf.to(device)` must be written `buf = buf.to(device)`: how is that different from moving the whole model, when the device was already detected?** ([video 41:47]({VIDEO}&t=2507s) and 56:42)
Detecting only picks the name: "cuda" if available, else "mps" on Apple silicon, else "cpu". `model.to(device)` moves the module's parameters in place
and returns the same module, so the result can be ignored. `buf.to(device)` returns a new tensor on the device and leaves `buf` where it was, so
without the assignment the first operation with the model fails with a device error ("same device" on CUDA; placeholder storage on mps). Modules move in place; tensors return copies.
:small[偵測只選定名字。模組 `.to()` 原地搬參數；張量 `.to()` 傳回新張量、原本的不動，所以一定要寫回 `buf = buf.to(device)`。]

**17. Because the batch or the number of tokens is small, many tokens stay unused, and that drives the loss down?** ([video 1:02:00]({VIDEO}&t=3720s), around 1:04:57)
Close, but the cause is the vocabulary, not the batch: tiny Shakespeare uses only 11,706 of GPT-2's 50,257 tokens, so 38,551 never occur. Learning to
stop predicting them takes the loss from 10.82 (an even guess over all 50,257) to 9.37 (an even guess over the 11,706); learning how often each occurs
takes it to 6.32, with no context at all. After 50 fresh batches the loss is 6.80, so the fast early fall is these easy gains; learning from context
is the slow part below 6.32. (OpenAI's trained GPT-2 scores 5.11 on the first batch.)
:small[原因在詞彙表，不在批次：tiny Shakespeare 只用了 11,706 個 token，38,551 個從不出現。學會不預測它們（10.82 → 9.37）、再學會出現頻率（6.32），都是容易的進步；6.32 以下才是從上下文學習。]

**18. Karpathy said to overfit first to check the architecture, and I noted his other checks earlier. Where are they?** ([video 56:42]({VIDEO}&t=3402s))
In the makemore lectures (the Build GPT study page): overfit one batch, then minibatches, then find a learning rate; split train, dev and test; fix the
initial loss (close to ln V); stop saturated units; look inside at activations, gradients and the update-to-data ratio near 1e-3. The Recipe tab now
collects them with this video's own checks (logits against OpenAI's, honest timing, speed-ups that leave the loss alone, evaluating the reference first),
each with this model's number.
:small[在 makemore 系列（Build GPT 研習頁）：先過擬合一個批次、再小批次、再找學習率；切分訓練/開發/測試；修正初始損失；避免飽和；看更新與數據比（約 1e-3）。「做法」分頁已把它們連同本片的檢查集中成一張清單。]

**19. "Attention Is All You Need" (section 3.4, citing reference [30]) ties the embedding because tokens with a similar meaning should get similar probabilities. How does one shared table do that?** ([video 1:06:14]({VIDEO}&t=3974s), around 1:08:16)
The top layer scores candidate token j with a dot product, h · w_j, between the last vector h and row j of `lm_head`. Tying makes that row the token's own
embedding, so score_j = h · e_j, and two tokens' scores differ by h · (e_a − e_b): small when their rows are close. On OpenAI's weights " Monday" and
" Tuesday" have rows with cosine 0.89 (random pairs 0.27); after "The meeting has been moved to next" they get 3.1% and 4.1%, while " cat" gets
0.000044%. So "near at the input" becomes "similar probability at the output" by itself, and the similarity is learned once instead of twice. Training
gains too: the classifier's gradient reaches all 50,257 rows at every step, the input lookup only the 67 tokens of a 4 × 32 batch; tied, every row
gets both. The idea is Press and Wolf, "Using the Output Embedding to Improve Language Models" (2017).
:small[頂層用點積 h · w_j 替候選 token 打分；共用後 w_j 就是該 token 自己的嵌入 e_j，所以兩個 token 的分數差是 h · (e_a − e_b)，兩行相近時差就小：]
:small[Monday 與 Tuesday 的行餘弦 0.89，機率 3.1% 與 4.1%，cat 只有 0.000044%。輸入端相近自然變成輸出端機率相近；分類器的梯度還會到達每一行。]

**20. `wte` and `lm_head` have the same shape, but every element is equal and even the address is the same. One is used before the network, the other after it: why the same values? A loop?** ([video 1:06:14]({VIDEO}&t=3974s), around 1:07:24)
No loop: the two names point at one object. The values flowing through the model do differ at the two ends: ids (B, T) become vectors (B, T, 768) at the
bottom, and the last vectors (B, T, 768) become logits (B, T, 50,257) at the top. Those are activations, computed fresh for every input. `wte.weight` and
`lm_head.weight` are not activations but weights: one fixed 50,257 × 768 table stored in the file, used twice, once by picking rows (`wte[idx]`) and once
by multiplying (`h @ W.T`). The `state_dict` lists that one tensor under two names, so the comparison compares the table with itself, and `data_ptr()`,
the memory address, is the same. Training never made a second copy: both gradients were added into the one table, so the names cannot drift apart.
:small[不是迴圈：兩個名字指向同一個物件。流經模型的激活值在兩端不同；但 `wte.weight` 和 `lm_head.weight` 是權重，是同一張存在檔案裡的表，用了兩次（挑行、相乘），]
:small[所以比較等於拿這張表和自己比。訓練時兩邊梯度都加進這一張表，永遠不會分開。]

**21. The shared table is only the token embedding, not the combined x, right? I follow the start (rows become part of x, attention, feed-forward, loss, backward updates the table). What is the other end?** ([video 1:06:14]({VIDEO}&t=3974s))
Right: only `wte` is shared; `wpe` is added at the bottom and never shared. The other end is the last layer, `lm_head`, after the 12 blocks and `ln_f`:
each position's final vector h (768 numbers) becomes 50,257 scores with the same table, `logits = h @ wte.weight.T`, one dot product per vocabulary row.

```
ids (B, T)
  |  wte: pick row id of the table            <- end 1, the bottom
tok (B, T, 768) + wpe[pos] (B, T, 768) = x    (wpe is not shared)
12 blocks: attention (communicate), MLP (think)
ln_f -> h (B, T, 768)
  |  lm_head: h @ wte.weight.T                <- end 2, the top: the same table
logits (B, T, 50,257) -> softmax -> -ln p(target) -> loss
```

Two corrections: no weight changes during the forward pass (attention and the MLP only transform vectors; weights change in `optimizer.step()` after
backward), and the loss compares the logits from this last end with the target token, not x. In backward, the gradient reaches the table from both ends.
:small[共用的只有 `wte`。另一端是最後的 `lm_head`：每個位置的 h（768 個數）與表的每一行做點積，得到 50,257 個分數（logits）。前向傳播不改權重；損失比較的是 logits 與目標 token。]

**22. The 2 in (2 · n_layer)^−0.5 is there because each block has two parts, attention and the feed-forward. If an architecture puts another part inside, a CNN layer say, would the number be other than 2?** ([video 1:13:47]({VIDEO}&t=4427s))
Yes. It counts how many times each block adds into the residual stream, since every addition adds its variance. Three branches per block (attention,
a convolution, an MLP) make N = 3 × 12 = 36 and a scale of 36^−0.5 = 0.167. Keeping GPT-2's 24 would leave the stream about √(36/24) = 1.22 times too wide
(measured on 36 random 768-number vectors: 1.28, against 1.05 with the right count). Flag only the layer that writes into the stream (each branch's last
projection, `NANOGPT_SCALE_INIT`), and count every branch that adds. Such models exist: the 2017 Transformer's decoder adds three times per block, and the
Conformer speech model puts a convolution module in every block.
:small[會。這個數數的是每個 block 往殘差流加了幾次。三個分支就是 N = 3 × 12 = 36、縮放 0.167；仍用 24 的話，殘差流會寬約 1.22 倍。只標記寫進殘差流的那一層。]

**23. After seeing the specs: I shouldn't train the model on Apple's GPU, right? I don't even know what precision it provides.** (the 5 · Optimization tab)
For a full training run, right: on the study page's M2 Max one pass of 10B tokens would take about 20 days in float32, and with PyTorch 2.1.2 training on
`mps` gave the CPU's loss but wrong gradients. The precisions are known, though, measured there: float32 works (10.6 TFLOPS); float16 works but is no
faster (10.9), because the M2's GPU has no Tensor Cores; bfloat16 fails on mps in that PyTorch; TF32 does not exist. The Optimization tab's "Measure this machine"
button shows the same for your own device. Use a Mac for writing the model, checking shapes, comparing logits with Hugging Face, the overfit test, short
runs and sampling, after checking one gradient against the CPU. Train for real on an NVIDIA GPU: Colab's free T4 with float16 and a gradient scaler, or a
rented A100 or H100 with bfloat16. Apple's own framework, MLX, is built for Apple's GPUs; it was not tested here.
:small[完整訓練：對，不要用 Mac（20 天，而且 PyTorch 2.1.2 的 mps 梯度有錯）。但精度已實測：float32 可用；float16 可用但不更快（沒有 Tensor Core）；bfloat16 不支援；沒有 TF32。]
:small[Mac 用來寫模型、查形狀、比對 logits、過擬合測試；真正訓練用 NVIDIA GPU。]
""")
    st.markdown("""
**24. Before speed, precision: does Apple provide FP64? Can I switch the Apple GPU to FP64?** (the 5 · Optimization tab)
No: Metal, the layer under PyTorch's `mps`, has no 64-bit float type, and PyTorch refuses ("the MPS framework doesn't support float64"). float64 runs on a
Mac's CPU (on the study page's M2 Max 0.395 TFLOPS against 1.41 in float32, 3.6× slower); the A100 has 9.7 TFLOPS, 19.5 on its FP64 Tensor Cores.
For training GPT, more precision is not the first priority: float64 keeps 52 mantissa bits, bfloat16 only 7, and GPT-2 trains well in bfloat16. Each
gradient comes from one random batch and is noisy far beyond float32's rounding (one row's gradient differs from the batch's by 5.7e-02; float32 rounding
moves it by 6.0e-08); mixed precision keeps float32 where rounding could pile up (weights, gradients, the sums inside matmuls, and on NVIDIA GPUs softmax, LayerNorm and
the loss; note 25 shows where the CPU and Apple's GPU differ); and
on the A100 bfloat16 is 16 to 32× faster than float64 and holds four times as many numbers. float64 is for scientific computing and for checking results.
:small[Apple GPU 不能用 FP64（Metal 沒有 64 位元浮點），CPU 可以但較慢。訓練 GPT 時精度不是首要：批次雜訊遠大於 float32 的捨入，需要精度的地方混合精度仍用 float32。]

**25. Extend the autocast part: explain each format and the part of PyTorch's documentation Karpathy says is readable; compare other frameworks, Apple's
especially; and if I have PyTorch code and want to change the format, how, and where?** ([video 1:39:38](https://www.youtube.com/watch?v=l8pRSuU81PU&t=5978s), around 1:42:39; the 5 · Optimization tab)
The formats: float32 (1 + 8 + 23 bits) holds the weights, gradients and AdamW's m and v; TF32 (1 + 8 + 10) exists only inside NVIDIA's Tensor Cores, for
float32 matmuls; bfloat16 (1 + 8 + 7) has float32's range, so it needs no gradient scaler; float16 (1 + 5 + 10) stops at 65,504 and needs one.
The documentation he recommends is [torch.amp](https://docs.pytorch.org/docs/stable/amp.html), only its `torch.autocast` part: never call `.half()` or
`.bfloat16()` on the model or the inputs; wrap only the forward pass and the loss; its "Autocast Op Reference" lists, per device, what runs in the lower
type (matmul, linear, bmm, conv), what is forced to float32 (on CUDA softmax, log_softmax, layer_norm, cross_entropy and others) and what promotes; an
operation on no list runs in its inputs' type. The CPU's lists differ, and the documentation gives none for Apple's GPU, though PyTorch's code has one.
Traced on the study page's M2 Max with PyTorch 2.11 (the "Trace autocast" button above does it on your device): the matmuls, the attention scale and
the mask run in 16 bits under autocast; LayerNorm and the residual adds stay float32 (the residual stream starts float32 and float32 + bfloat16 is float32); the attention softmax stays
float32 on the Apple GPU but drops to bfloat16 on the CPU; the loss is all float32 on the CPU, but on the Apple GPU its log_softmax runs in 16 bits.
Apple: PyTorch's `mps` takes `torch.autocast(device_type="mps", dtype=torch.float16)` in 2.11 (not in 2.1.2), with `GradScaler("mps")`; MLX's
documentation describes no autocast (`model.set_dtype(mx.bfloat16)` casts the weights too; `mx.softmax(x, precise=True)` sums in float32; `MLX_ENABLE_TF32=0` turns off its reduced-
precision float32 matmuls); Core ML fixes the format at conversion, float16 by default (FLOAT32 for the whole model, or a transform for chosen layers).
On that M2 Max, a matmul ran at 11.0 TFLOPS in float32, 11.8 in float16 and 5.6 in bfloat16, and one training step took 581 ms in float32, 615 ms with
float16 autocast and 851 ms with bfloat16: no speed-up on that M2 Max (memory, which 16 bits may save, was not measured).
How and where: the code in the Optimization tab (rung 2). Choose bfloat16 + TF32 on an A100 or H100, float16 + a gradient scaler on a V100 or T4, float32 on that M2 Max. Never
`model.bfloat16()` for training: a step of 6e-4 on a weight of 1.0 rounds back to 1.0 in bfloat16, because its next number below 1.0 is 0.99609375.
:small[四種格式各有用途；文件重點是只包住前向傳播和損失、不要轉換模型；實測顯示 CPU 和 Apple GPU 把不同運算留在 float32；在那部 M2 Max 上 16 位元沒有更快。]

**26. Set up a checking mechanism, an observability mechanism, for every step: tokens per second, dt and the loss.** (the 5 · Optimization tab)
`steplog.py` keeps Karpathy's print line (an honest dt, timed after the GPU finishes, and tok/s = B·T / dt), writes every step to a JSON-lines file and
checks it: init (step 0's loss more than 1 away from ln 50,257 = 10.82), nonfinite (a NaN or inf loss stops the run), warmup (each run's first step,
left out of the median) and slow (more than 2 × the median of the run's earlier steps). Each check is tested in the file's self-check by planting its defect,
and so is the wait for the GPU under every way of naming it ("cuda:1", "mps:0"). On the study page's M2 Max the full model ran 7,056 tokens/s in float32;
6 × 124,439,808 × 7,056 ≈ 5.3 TFLOP/s, about 48% of what that GPU's plain matmul reaches: a simplified MFU (6 × parameters only, against the measured
matmul rather than a data-sheet peak). Later the line gains the gradient norm and learning rate (Section 3), and validation loss and HellaSwag (also Section 3):
`log.end(step, loss, norm=norm, lr=lr)`. Then set tokens_per_step to B · T · grad_accum_steps · the number of GPUs, and start the clock after the
evaluation that runs every 250 steps, or each of those steps is flagged slow.
:small[`steplog.py` 每步記錄損失、dt、tok/s，並檢查起始損失、NaN、熱身步和慢步；每項檢查都用植入缺陷測試過。]

**27. Computers are base 2: should layer widths be powers of 2 (64, 128, 1,024)? Is there research on how many neurons a layer should have?** (the 5 · Optimization tab, rung 5)
Multiples matter, not powers. The GPU cuts each matrix into tiles, and [NVIDIA's matrix-multiplication guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
asks for sizes that are multiples of 8 numbers in 16-bit formats (64 on the A100), adding that multiples of larger powers of two can help further. So what counts
is how many factors of 2 a size has: GPT-2's 768 = 2⁸ × 3 is not a power of 2 but divides by 256; 1,000 = 2³ × 5³ divides only by 8; 50,257 has none, hence 50,304.
Stacking a second 1,024 → 1,024 layer doubles the weights (2²⁰ → 2²¹) because the widths are equal, not because 1,024 is a power of 2.
The learning itself has no base-2 nature. [Kaplan et al. 2020](https://arxiv.org/abs/2001.08361): total size matters far more than width or depth over a wide range.
Widths are set as ratios (MLP 4 × the width; heads 64 wide); [Llama's code](https://github.com/meta-llama/llama/blob/main/llama/model.py) takes 8/3 × the width and
rounds up to a multiple of 256 (4,096 → 11,008 = 43 × 256): the ratio serves learning, the rounding the hardware. [ResNet](https://arxiv.org/abs/1512.03385) doubles
the channels when the image halves, to keep each layer's compute the same; [RegNet](https://arxiv.org/abs/2003.13678) finds good widths follow a quantized linear rule.
RAM: a computer's memory is a number of chips times the chip size, so totals need not be powers of 2 (the M2 Max came with 32, 64 or 96 GB); what links memory to
neurons is that it is read in fixed chunks (128-byte cache lines on that M2 Max), and a row of 768 float32 weights is exactly 24 of them.
:small[要緊的是倍數，不是次方：一個大小含多少個 2 的因數。學習本身不依賴二進位；研究找到的是總大小和比例。]

**28. Rename Speed to Optimization; list every example one by one, from no autocast and no compile to both, and from operations written by hand to compiled ones;
a large part on torch.compile and the memory architecture; FlashAttention 1 and 2; and in every section, what each step added.** (the 5 · Optimization tab)
The tab is now a ladder of six rungs, each with its code, commented, and a button that measures its mechanism here. Rung 3 explains the GPU's memory
(registers and SRAM on the chip, HBM outside), why GELU or a mask is memory-bound while a matmul is not, and shows the kernel `torch.compile` writes for GELU:
one load, every step in registers, one store. Rung 4 writes out FlashAttention 1 and 2 (`flash_attention.py`) and counts what each moves. The Train and
Optimization tabs end with a table of what each step added. `colab/section2.ipynb` runs the same ladder on Colab's GPU, after a one-step check of the architecture.
:small[分頁改為六級階梯；第 3 級講 GPU 記憶體與 compile 生成的 kernel；第 4 級寫出 FlashAttention 1 和 2；訓練和優化分頁結尾各有一張「加了甚麼」表。]
""")
    st.markdown("**Section 3** · See tabs 6–8 for the training loop. Section 4 results are outlined in Recipe.  \n第六至八個分頁展示訓練迴圈，第四節的結果見做法分頁。")
