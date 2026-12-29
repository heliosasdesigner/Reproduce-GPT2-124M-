"""HellaSwag accuracy for a GPT-2 model, as in Section 3 of the video (3:30:00 onwards): each question is a context
and four endings; the model picks the ending with the lowest average loss per ending token ("acc_norm").

The video downloads the questions from GitHub (rowanz/hellaswag). That repository has been blocked since 2026-09-14
(HTTP 451), so this reads the same 10,042 validation questions from Hugging Face's copy, Rowan/hellaswag.

  python hellaswag_eval.py --download                 # once: fetches the validation file into hellaswag/
  python hellaswag_eval.py log/model_19073.pt [...]   # accuracy of saved checkpoints, one GPU or the CPU
"""
import argparse
import os

import torch

from section3 import ending_losses

REPO, FILE = "Rowan/hellaswag", "data/validation-00000-of-00001.parquet"
DEFAULT = os.path.join("hellaswag", FILE)


def download(root="hellaswag"):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, FILE, repo_type="dataset", local_dir=root)


def examples(path=DEFAULT):
    import pyarrow.parquet as pq
    for row in pq.read_table(path, columns=["ctx", "endings", "label"]).to_pylist():
        yield dict(ctx=row["ctx"], endings=row["endings"], label=int(row["label"]))


def render(enc, ex):
    """Four rows: the shared context, then one ending each, padded with 0 to the longest row. mask marks the ending
    tokens, the only ones scored."""
    ctx = enc.encode(ex["ctx"])
    ends = [enc.encode(" " + e) for e in ex["endings"]]  # GPT-2's tokens carry the space before a word
    width = max(len(ctx) + len(e) for e in ends)
    tokens = torch.zeros(4, width, dtype=torch.long)
    mask = torch.zeros(4, width, dtype=torch.bool)
    for i, e in enumerate(ends):
        tokens[i, :len(ctx) + len(e)] = torch.tensor(ctx + e)
        mask[i, len(ctx):len(ctx) + len(e)] = True
    return tokens, mask, ex["label"]


@torch.no_grad()
def evaluate(model, device, path=DEFAULT, rank=0, world=1, limit=None):
    """Returns (correct, total) for this rank's share: question i goes to rank i % world."""
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    model.eval()
    correct = total = 0
    for i, ex in enumerate(examples(path)):
        if limit is not None and i >= limit:
            break
        if i % world != rank:
            continue
        tokens, mask, label = render(enc, ex)
        tokens, mask = tokens.to(device), mask.to(device)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
            logits, _ = model(tokens)
        pred = ending_losses(logits.float(), tokens, mask).argmin().item()
        correct += int(pred == label)
        total += 1
    return correct, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="*")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--file", default=DEFAULT)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.download:
        print("saved", download())
    from gpt2_model import GPT
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for path in args.checkpoints:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = GPT(ck["config"]).to(device)
        model.load_state_dict(ck["model"])
        correct, total = evaluate(model, device, args.file, limit=args.limit)
        print(f"{path}: step {ck['step']} HellaSwag {correct}/{total} = {correct / total:.4f}")


if __name__ == "__main__":
    main()
