"""Run one tiny GPT update with python or torchrun. No files or downloads."""
import os
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from section3 import example, optimizer, rank_window, train_step


def local_batches(rank, world_size, device):
    # Same 256 prediction targets for every run, split into 32 groups of 8.
    if 32 % world_size:
        raise ValueError("The demo needs a world size that divides 32.")
    ids = torch.randint(8, (257,), generator=torch.Generator().manual_seed(42)).to(device)
    batches = []
    for micro in range(32 // world_size):
        start, end = rank_window(rank, world_size, 1, 8, micro)
        batches.append((ids[start:end].view(1, 8), ids[start+1:end+1].view(1, 8)))
    return batches


def main():
    # torchrun supplies these variables. Rank zero is a valid worker.
    ddp = "RANK" in os.environ
    if ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
    else:
        rank, local_rank, world_size = 0, 0, 1
    master_process = rank == 0

    cuda = torch.cuda.is_available()
    device = f"cuda:{local_rank}" if cuda else "cpu"
    if cuda:
        torch.cuda.set_device(local_rank)
    if ddp:
        dist.init_process_group(backend="nccl" if cuda else "gloo")

    try:
        model, _, _ = example()
        model = model.to(device)
        if ddp:
            model = DDP(model, device_ids=[local_rank] if cuda else None)

        batches = local_batches(rank, world_size, device)
        offset = batches[0][0].storage_offset()
        sys.stdout.write(f"DDP={ddp} rank={rank} local_rank={local_rank} world_size={world_size} "
                         f"device={device} first_offset={offset} passes={len(batches)}\n")
        sys.stdout.flush()
        stats = train_step(model, optimizer(model), batches, step=0)
        if master_process:
            print(f"Update 1 | loss={stats['loss']:.7f} | norm={stats['norm']:.7f}")
    finally:
        if ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
