"""Hold-out split and data loaders shared by the image, video, and multimodal pretraining recipes."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import (
    DataLoader,
    Dataset,
    DistributedSampler,
    IterableDataset,
    RandomSampler,
    Subset,
)

from cleanjepa.configs.schema import DataConfig


def holdout_split(dataset: Dataset[Any], batch_size: int) -> tuple[Dataset[Any], Dataset[Any] | None]:
    """Split off a random tenth of `dataset` for validation, the same one in every run.

    Validation gets at least 2 samples and training keeps at least `batch_size`. A dataset too small
    for both is returned whole, with `None` for validation.
    """
    total = len(dataset)
    if total < batch_size + 2:
        return dataset, None
    val_count = min(max(2, int(total * 0.1)), total - batch_size)
    perm = torch.randperm(total, generator=torch.Generator().manual_seed(0)).tolist()
    return Subset(dataset, perm[val_count:]), Subset(dataset, perm[:val_count])


def build_pretrain_loaders(
    cfg: DataConfig,
    train_ds: Dataset[Any],
    val_ds: Dataset[Any] | None,
    *,
    rank: int,
    world_size: int,
    pin_memory: bool,
    shuffle_rng: torch.Generator,
) -> tuple[DataLoader[Any], DataLoader[Any] | None]:
    """Build the training loader of this rank and the validation loader.

    `cfg.batch_size` is the global batch, split evenly over the ranks. Training drops the last
    partial batch. Validation reads the whole `val_ds` in order on every rank.

    Args:
        cfg: Data settings (`batch_size`, `num_workers`).
        train_ds: Training dataset. An `IterableDataset` brings its own order and length.
        val_ds: Held-out dataset, or `None`.
        rank: Index of this process.
        world_size: Number of processes. With more than one, reshuffle each epoch with
            `train_loader.sampler.set_epoch`.
        pin_memory: Use pinned host memory, for training on CUDA.
        shuffle_rng: Shuffles the samples of a single process. Reseed it each epoch.
    """
    if cfg.batch_size % world_size != 0:
        raise SystemExit(
            f"data.batch_size ({cfg.batch_size}) must be divisible by world_size ({world_size})."
        )
    rank_batch = cfg.batch_size // world_size
    workers: dict[str, Any] = {"num_workers": cfg.num_workers, "pin_memory": pin_memory}

    if isinstance(train_ds, IterableDataset):
        train_loader = DataLoader(train_ds, batch_size=rank_batch, drop_last=True, **workers)
    else:
        sampler = (
            DistributedSampler(train_ds, num_replicas=world_size, rank=rank, drop_last=True)
            if world_size > 1
            else RandomSampler(train_ds, generator=shuffle_rng)
        )
        # Its own generator, so that starting an epoch draws nothing from the global RNG.
        train_loader = DataLoader(
            train_ds,
            batch_size=rank_batch,
            sampler=sampler,
            drop_last=True,
            generator=torch.Generator(),
            **workers,
        )
        if len(train_loader) == 0:
            raise SystemExit(
                f"data.batch_size={cfg.batch_size} is larger than the training dataset "
                f"({len(train_ds)} samples)."
            )
    if val_ds is None:
        return train_loader, None
    return train_loader, DataLoader(val_ds, batch_size=min(rank_batch, len(val_ds)), **workers)
