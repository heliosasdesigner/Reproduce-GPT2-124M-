"""Turn a training checkpoint into a Hugging Face model folder: model.safetensors (weights only, no optimizer state),
config.json, log.txt and README.md, the model card, filled in from the checkpoint and log.txt.

  python export_hf.py log/model_19073.pt --repo YOUR_NAME/YOUR_REPO   # writes hf_export/
  python export_hf.py log/model_19073.pt --repo YOUR_NAME/YOUR_REPO --hellaswag 0.3012   # a score measured afterwards
  hf upload YOUR_NAME/YOUR_REPO hf_export . --commit-message "GPT-2 124M, 10B FineWeb-Edu tokens"
"""
import argparse
import dataclasses
import json
import os
import shutil
import subprocess

import torch
from safetensors.torch import save_model

from gpt2_model import GPT

VIDEO = "https://www.youtube.com/watch?v=l8pRSuU81PU"
CODE = "https://github.com/heliosasdesigner/Reproduce-GPT2-124M-"


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def card(c, step, batch, gpus, val_loss, hellaswag, code_commit, repo, run):
    hella = "not measured" if hellaswag is None else f"{hellaswag:.4f}"
    at = f"at commit `{code_commit}`" if code_commit else "(commit not recorded: the files were copied without git)"
    return f"""---
datasets:
- HuggingFaceFW/fineweb-edu
language:
- en
library_name: pytorch
tags:
- gpt2
- from-scratch
---

# GPT-2 (124M) trained from scratch on FineWeb-Edu

A study reproduction of Andrej Karpathy's video [Let's reproduce GPT-2 (124M)]({VIDEO}): the GPT-2 small architecture
({c.n_layer} layers, {c.n_head} heads, {c.n_embd} wide, vocabulary {c.vocab_size:,}), trained from random weights.

| | this model | OpenAI GPT-2 124M (the video's figures) |
|---|---|---|
| training tokens | {step * batch / 1e9:.1f}B ({step:,} steps of {batch:,}), on {gpus} GPU(s) with DDP | about 100B (WebText) |
| validation loss, FineWeb-Edu shard held out from training | {val_loss:.4f} | 3.2924 |
| HellaSwag, 10,042 validation questions | {hella} | 0.2945 |

Code: [{CODE}]({CODE}) {at}; the model is `gpt2_model.py`, the training run `train_gpt2.py`. `log.txt` holds the
validation loss{" and HellaSwag" if run["hellaswag"] else ""} every {run["eval_every"]} steps and the training loss of every step.

## Load

```python
import json
from huggingface_hub import hf_hub_download
from safetensors.torch import load_model
from gpt2_model import GPT, GPTConfig  # from the code repository above

repo = "{repo}"
model = GPT(GPTConfig(**json.load(open(hf_hub_download(repo, "config.json")))))
load_model(model, hf_hub_download(repo, "model.safetensors"))
```

Text goes in and out through tiktoken's `gpt2` encoding.

## Limits

A 124M base model: it continues text; it does not follow instructions, and it repeats itself and makes things up.

## Training data

Trained on [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (sample-10BT) by Hugging Face,
released under the [Open Data Commons Attribution License (ODC-By) v1.0](https://opendatacommons.org/licenses/by/1-0/);
its use is also subject to [CommonCrawl's Terms of Use](https://commoncrawl.org/terms-of-use).

```
@misc{{lozhkov2024fineweb-edu,
    author    = {{ Lozhkov, Anton and Ben Allal, Loubna and von Werra, Leandro and Wolf, Thomas }},
    title     = {{ FineWeb-Edu: the Finest Collection of Educational Content }},
    year      = 2024,
    url       = {{ https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu }},
    doi       = {{ 10.57967/hf/2497 }},
    publisher = {{ Hugging Face }}
}}
```
"""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--log", help="the run's log.txt (default: beside the checkpoint)")
    p.add_argument("--hellaswag", type=float, help="final HellaSwag score, if log.txt has none for the last step")
    p.add_argument("--out", default="hf_export")
    p.add_argument("--repo", default="YOUR_NAME/YOUR_REPO", help="the Hugging Face repo, for the model card's loading example")
    args = p.parse_args(argv)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    log = args.log or os.path.join(os.path.dirname(args.checkpoint), "log.txt")
    hella = args.hellaswag
    if hella is None:
        rows = [line.split() for line in open(log)]
        hella = next((float(v) for s, kind, v in reversed(rows) if kind == "hella" and int(s) == ck["step"]), None)
    model = GPT(ck["config"])
    model.load_state_dict(ck["model"])
    os.makedirs(args.out, exist_ok=True)
    save_model(model, os.path.join(args.out, "model.safetensors"))  # the tied embedding and output weights are stored once
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(dataclasses.asdict(ck["config"]), f, indent=2)
    shutil.copy(log, os.path.join(args.out, "log.txt"))
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write(card(ck["config"], ck["step"], ck["args"]["total_batch"], len(ck["rng"]), ck["val_loss"], hella, commit(), args.repo, ck["args"]))
    print(f"wrote {args.out}: step {ck['step']}, val {ck['val_loss']:.4f}, HellaSwag {hella}")


if __name__ == "__main__":
    main()
