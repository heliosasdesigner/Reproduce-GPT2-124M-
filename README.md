# Reproduce GPT-2 (124M): a study app

Runnable study notes for Andrej Karpathy's lecture [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU), the last video of *Neural Networks: Zero to Hero*. The model code follows his [build-nanogpt](https://github.com/karpathy/build-nanogpt) repository at commit `9ac321e`, the end of the lecture's Section 1.

Run the parameter counts, weight loading, sampling and first training steps on your device. The shape tables, the lecture's A100 timings and the Colab T4 results are recorded references.

## What is in it

The app uses English headings and explanations with Traditional Chinese captions. The study tabs cover Sections 1–4 (0:00 – 4:01:26).

| Tab | What you can do |
|---|---|
| 1 · Target | Count GPT-2's parameters, tensor by tensor, for all four sizes, and set them against the paper's Table 2 and OpenAI's later correction. Meet the second paper Karpathy uses, GPT-3's, whose GPT-3 Small is the same model with a longer context. See the finish line, the validation loss to beat, and time how long one 10B-token pass would take on your machine. Compare the 2017 fixed position waves with GPT-2's learned position table. |
| 2 · Model | Compare the 2017 Transformer with GPT-2, drawn side by side: what was removed, moved and added, and how the GPT class mirrors it. See the pre-norm block, GELU's tanh form against the exact one, and the shapes through attention for any B, T and number of heads. Load OpenAI's weights by name, with the Conv1D transposes, and compare our logits with Hugging Face's. |
| 3 · Sample | See the prompt's tokens and the real next-token probabilities, then use top-k sampling from OpenAI's model and from an untrained one. |
| 4 · Train | Preview batches from tiny Shakespeare. Train with B = 4 and T = 32, compare repeated and fresh batches, and verify the first AdamW update on one attention weight. Check weight tying, initialisation and residual scaling. |
| 5 · Optimization | Section 2 as a ladder, one change at a time: float32 and honest timing, TF32, bfloat16 autocast, `torch.compile`, flash attention, vocab 50,304. Each rung has its code, commented, and a button that measures its mechanism here. |
| 6 · Training settings | Section 3 in the video's order, with GPT-3's settings as the reference: AdamW hyperparameters, gradient clipping, the learning-rate schedule (compare cosine, constant, linear and exponential), the skipped batch-size schedule, weight decay and fused AdamW, then gradient accumulation. Run the two MSE examples in order to see why four equal micro-batches need a factor of 1/4. |
| 7 · Data parallel (DDP) | One process per GPU: launch, splitting the data, averaging gradients, when to synchronize, what rank 0 prints and closing the process group, each with a diagram. |
| 8 · Data and evaluation | Token shards, validation, sampling and checkpoints, and scoring four endings. Run eight tiny CPU updates and score four invented endings. |
| 9 · Results | Section 4: the run against OpenAI's GPT-2 and GPT-3 baselines, checkpoints, llm.c, and the four errata published after the video. |
| Recipe | Follow the steps and checks for all four sections. |
| Study notes | Review questions and preview the shapes in Section 4. |

The study tabs include **Shape** tables showing each line of the video's code that makes or changes a tensor's shape, with the shape before and after. A wrong reshape often runs without an error, so these are worth checking before you write the code. The table comes from `shapes.json`, which is measured by replaying that code on the real model and checked against the shapes read off the video (105 rows, all four sections).

The **5 · Optimization** tab covers Section 2 as a ladder of six rungs, each keeping the ones before it: the video's A100 times, a number in float32, TF32 (emulated), bfloat16 and float16, and buttons that measure the mechanism behind each rung on your device (honest timing, the kernel `torch.compile` writes for GELU and the bytes it saves, the one-call attention, 50,257 against 50,304). It explains the GPU's memory (registers and SRAM on the chip, HBM outside) and why fusion helps, and writes out FlashAttention 1 and 2 as plain PyTorch loops (`flash_attention.py`, checked against the four-line attention, with a count of every number each version moves; `python flash_attention.py` runs its self-check). It ends with a table of everything Sections 1 and 2 added and why.

The Optimization tab also traces autocast operation by operation on your device (which operations run in 16 bits and which stay float32), shows where each piece of mixed-precision code goes, and trains 10 steps under `steplog.py`, which writes one line per step (loss, dt, tokens/s) to a JSON-lines file and flags a wrong starting loss, a NaN loss (the run stops), the warm-up step and a slow step. Use it in your own loop with `log.start()` and `log.end(step, loss)`; `python steplog.py` runs its self-check.

The Section 3 example (tabs 6–8) runs on invented token IDs with a one-block model. Run `python section3.py` to reproduce the trace. Run `python test_section3.py` for the numerical checks and a comparison of one batch against two local Gloo processes. The example uses CPU gradients and makes no estimate of multi-GPU speed or benchmark accuracy.

The **Recipe** tab (`RECIPE.md`) goes from zero to the full run: first a small GPT built a block at a time on a laptop (`zero_gpt.py`), then all four sections of the video as steps to repeat, then the run on rented GPUs, then the same checks on another open-weight model. Each step says how to check it and what usually goes wrong, shows its code where it adds any, and the recipe ends with Karpathy's checks in one list.

The Train tab also opens `optimizer.step()`: torch.optim's own SGD, Adam and AdamW run on a two-weight valley, with each step's gradient, m and v, and a Play button that draws the three paths.

To follow a training step in the code, start with [DataLoaderLite.next_batch and GPT.forward](gpt2_model.py), then find `train_btn` in [app.py](app.py). The targets are shifted by one token. Cross-entropy scores all 128 positions. The first two points on the repeated-batch curve compare the same examples before and after one update. The fresh-batch curve changes the examples too.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Or run the same steps on Colab's GPU, cell by cell as in the video: open [`colab/section1.ipynb`](https://colab.research.google.com/github/heliosasdesigner/Reproduce-GPT2-124M-/blob/main/colab/section1.ipynb) in Colab, choose Runtime → Change runtime type → T4 GPU, and run the cells from the top. No Hugging Face sign-in is needed. For Section 2, [`colab/section2.ipynb`](https://colab.research.google.com/github/heliosasdesigner/Reproduce-GPT2-124M-/blob/main/colab/section2.ipynb) first checks the architecture with one autocast step from random weights, then trains under autocast, runs the six rungs of the ladder on the GPU, prints the kernel `torch.compile` writes, and compares the four-line attention with the fused call.

### One distributed update

From the repository folder, run each command separately in the app's Python environment.

```bash
python ddp_demo.py
torchrun --master-addr=127.0.0.1 --nproc-per-node=1 ddp_demo.py
torchrun --master-addr=127.0.0.1 --nproc-per-node=2 ddp_demo.py
```

The demo uses 256 synthetic targets. Rank 0 prints the result in every run. Each worker prints its own device, first offset and backward count. CPU workers use Gloo. On CUDA, use one visible GPU per worker with NCCL. To run the two-worker CPU example on a machine with a single GPU, prefix the command with `CUDA_VISIBLE_DEVICES=""` in a POSIX shell. No weights or data are downloaded.

Check the app, from the repository folder:

```bash
python test_app.py
```

The test asserts the 124,439,808 parameter count. It then renders every tab headlessly, before and after loading the weights. It checks the paper's table against the counts, that every row of `shapes.json` shows in exactly one Shape table, that Adam's weight decay ends near the L2 minimum while AdamW's does not (and that the two match with no decay), times three full-size training steps, checks that our logits match Hugging Face's, and runs a short training and sampling.

### The full run: GPT-2 124M on 10B tokens

These scripts run the video's final training on a rented GPU machine (two GPUs or more), with this repository's model:

- `prep_fineweb.py` downloads FineWeb-Edu `sample-10BT` (14 parquet files, 28.5 GB) one file at a time and writes 100 shards of 100M GPT-2 tokens (about 20 GB; shard 0 is validation).
- `hellaswag_eval.py --download` fetches the 10,042 HellaSwag validation questions from Hugging Face (`Rowan/hellaswag`). The GitHub copy the video uses is no longer reachable. Given checkpoint files, it scores them afterwards.
- `train_gpt2.py` trains for 19,073 steps of 524,288 tokens. Compared with the video's final code, it saves resume-safe checkpoints (the optimizer state, each rank's RNG and the loader position as well), compiles only the training step, so validation, HellaSwag and samples still run, and prints a cost guard after 100 steps.
- `export_hf.py` turns the final checkpoint into a Hugging Face model folder: `model.safetensors` (the weights only, about 0.55 GB instead of the checkpoint's 1.5 GB), `config.json`, `log.txt` and a model card with the results and FineWeb-Edu's ODC-By attribution.

```bash
python prep_fineweb.py
python hellaswag_eval.py --download
torchrun --standalone --nproc_per_node=2 train_gpt2.py --usd-per-gpu-hour 0.80
torchrun --standalone --nproc_per_node=2 train_gpt2.py --usd-per-gpu-hour 0.80 --resume log/model_05000.pt
python export_hf.py log/model_19073.pt --repo YOUR_NAME/YOUR_REPO
hf upload YOUR_NAME/YOUR_REPO hf_export .
```

`python test_train.py` checks them on the CPU in about 40 seconds. 20 straight steps must give the same losses as 10 steps, a resume and 10 more, on one process and on two. A resume without the optimizer state, or without the loader position, must not. It also checks the cost guard against a worked example, the shard writer, the HellaSwag scoring and the export. CUDA, `torch.compile` and the real data are not covered on the CPU.

## Downloads at runtime (nothing large is stored here)

- **OpenAI's GPT-2 124M weights**, about 550 MB, from Hugging Face [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2). They download the first time you press **Load OpenAI's weights**, and Hugging Face keeps them in its own cache (by default `~/.cache/huggingface`). They are never written to this repository.
- **tiny Shakespeare**, 1.1 MB, from Karpathy's [char-rnn](https://github.com/karpathy/char-rnn) repository. It downloads into `data/` (ignored by git) the first time the Train tab needs it.

## Tested with

Python 3.10, torch 2.1.2, transformers 4.49.0, tiktoken 0.6.0, streamlit 1.56.0 and pandas 1.5.2, on an Apple M2 Max. Everything runs on the CPU by default. With torch 2.1.2, training on the Mac's GPU (`mps`) gave wrong gradients: the loss matched the CPU's, the gradients did not. That backend also has no bfloat16, autocast or `torch.compile`. So real training, and Section 2's speed-ups, need an NVIDIA GPU (for example Colab) or a newer PyTorch.

## Credits

The lecture and the code it builds are Andrej Karpathy's: [the video](https://www.youtube.com/watch?v=l8pRSuU81PU) and [build-nanogpt](https://github.com/karpathy/build-nanogpt). The weights are OpenAI's GPT-2, as released through Hugging Face. Karpathy's code is used under the MIT License: see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

### Sources and licences

Every outside source the app, the training run and the Recipe use, with its licence as the source itself states it (read 2026-12-29).

| Source | What it is used for | Licence |
|---|---|---|
| Andrej Karpathy's videos [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) and [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) | what the app teaches, by linked timestamps | linked, not copied |
| [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt) | the model, training, data and HellaSwag code | MIT, as its README states (no LICENSE file); see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) |
| [karpathy/ng-video-lecture](https://github.com/karpathy/ng-video-lecture) | `zero_gpt.py`, the Recipe's first seven steps | MIT, as its README states (no LICENSE file); see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) |
| [karpathy/char-rnn](https://github.com/karpathy/char-rnn), Tiny Shakespeare | the text the small models train on, downloaded when the code runs | MIT, as its README states |
| [openai-community/gpt2](https://huggingface.co/openai-community/gpt2), OpenAI's GPT-2 124M weights | loaded to prove the model right; not in this repository | MIT on the model card; OpenAI's [openai/gpt-2](https://github.com/openai/gpt-2) calls its licence "Modified MIT License" |
| [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), sample-10BT | the 10B training tokens, downloaded on the training machine | ODC-By v1.0, and subject to Common Crawl's Terms of Use |
| [Rowan/hellaswag](https://huggingface.co/datasets/Rowan/hellaswag) | the 10,042 validation questions, downloaded when the score runs; none is in this repository | no licence on the dataset card; the original rowanz/hellaswag on GitHub has been blocked since 2026-09-14 (HTTP 451, a DMCA notice) |
| [PyTorch](https://github.com/pytorch/pytorch), [transformers](https://github.com/huggingface/transformers), [huggingface_hub](https://github.com/huggingface/huggingface_hub), [tiktoken](https://github.com/openai/tiktoken) | libraries installed with pip, not copied | PyTorch: BSD-style LICENSE; transformers and huggingface_hub: Apache-2.0; tiktoken: MIT |
