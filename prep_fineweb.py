"""FineWeb-Edu sample-10BT as GPT-2 token shards, the data of Section 3 (3:10:21 onwards).

Each document becomes <|endoftext|> followed by its tokens; the tokens fill shards of 100M uint16 values (.npy),
and shard 0 is the validation shard, as in the video. The 14 parquet files (28.5 GB, read 2026-12-29) are fetched one
at a time, tokenised and deleted, so the disk holds one 2.2 GB file besides the ~20 GB of shards.

  python prep_fineweb.py                  # writes edu_fineweb10B/edufineweb_{val,train}_NNNNNN.npy
"""
import argparse
import multiprocessing as mp
import os

import numpy as np

REPO, SUBSET = "HuggingFaceFW/fineweb-edu", "sample/10BT/"
SHARD = 100_000_000
_enc = None


def tokenize(text):
    global _enc
    if _enc is None:
        import tiktoken
        _enc = tiktoken.get_encoding("gpt2")
    ids = np.array([_enc.eot_token] + _enc.encode_ordinary(text))
    assert ids.max() < 2**16, "GPT-2 ids fit in uint16"
    return ids.astype(np.uint16)


class ShardWriter:
    """Fills shards of `size` tokens in order; a document that does not fit continues in the next shard."""

    def __init__(self, out, size=SHARD):
        self.out, self.size = out, size
        self.buf, self.n, self.index = np.empty(size, dtype=np.uint16), 0, 0
        os.makedirs(out, exist_ok=True)

    def add(self, ids):
        while len(ids):
            take = min(len(ids), self.size - self.n)
            self.buf[self.n:self.n + take] = ids[:take]
            self.n += take
            ids = ids[take:]
            if self.n == self.size:
                self.flush()

    def flush(self):
        if self.n:
            split = "val" if self.index == 0 else "train"
            np.save(os.path.join(self.out, f"edufineweb_{split}_{self.index:06d}.npy"), self.buf[:self.n])
            self.index, self.n = self.index + 1, 0


def process(path, writer, pool, batch=1024):
    import pyarrow.parquet as pq
    for rows in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=batch):
        for ids in pool.imap(tokenize, rows.column(0).to_pylist(), chunksize=16):
            writer.add(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="edu_fineweb10B")
    ap.add_argument("--tmp", default="fineweb_parquet")
    args = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.startswith(SUBSET) and f.endswith(".parquet"))
    print(f"{len(files)} parquet files in {REPO}/{SUBSET}")
    writer = ShardWriter(args.out)
    with mp.Pool(max(1, os.cpu_count() // 2)) as pool:
        for i, name in enumerate(files):
            path = hf_hub_download(REPO, name, repo_type="dataset", local_dir=args.tmp)
            process(path, writer, pool)
            os.remove(os.path.realpath(path))  # old huggingface_hub versions leave a link to a cached copy
            print(f"file {i + 1}/{len(files)} done; {writer.index} shards written", flush=True)
    writer.flush()
    print(f"done: {writer.index} shards in {args.out}")


if __name__ == "__main__":
    main()
