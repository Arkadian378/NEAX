"""Streams and datasets.

Class-incremental streams (Split CIFAR-100/10, CORe50 NC) are built with Avalanche 0.6.0 so that the
class order of seed ``s`` is the one of the paper; Permuted MNIST (domain-incremental) uses
torchvision; ``synthetic`` needs nothing and is only a wiring check.

Experience identities are used to build the stream and the accuracy matrix R only; the learners never
receive a task identifier.

Development splits
------------------
``dev_fraction`` replaces the official test sets by a stratified hold-out of each experience's
*training* data (evaluated with the deterministic eval transform), so hyper-parameters can be tuned
without ever touching the test data.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset, TensorDataset


@dataclass
class DataBundle:
    train_sets: List[Dataset]
    test_sets: List[Dataset]
    classes: List[List[int]]              # classes of each experience (training stream)
    input_shape: tuple
    n_classes: int
    tag: str
    version: str
    avalanche_train_exps: Optional[list] = None    # needed by the native Avalanche baselines
    dev_info: Optional[list] = None


# ------------------------------------------------------------------------------ helpers
def sample_xy(item):
    """(x, y) of a dataset item or a collated batch (Avalanche appends a task label)."""
    if isinstance(item, dict):
        return item.get("x", item.get("image")), item.get("y", item.get("label"))
    return item[0], item[1]


def dataset_targets(ds) -> List[int]:
    for key in ("targets", "labels"):
        try:
            raw = getattr(ds, key)
            if raw is not None and len(raw) == len(ds):
                return [int(y) for y in raw]
        except (TypeError, AttributeError, ValueError):
            pass
    return [int(sample_xy(ds[i])[1]) for i in range(len(ds))]


def stratified_subset(ds, per_class: Optional[int], seed: int):
    """At most ``per_class`` random examples of every class (debugging aid)."""
    if per_class is None:
        return ds
    y = np.asarray(dataset_targets(ds))
    rng = np.random.default_rng(seed)
    keep: List[int] = []
    for c in sorted(set(y.tolist())):
        cand = np.flatnonzero(y == c)
        keep.extend(map(int, rng.choice(cand, size=min(per_class, len(cand)), replace=False)))
    return Subset(ds, sorted(keep))


def split_train_dev(ds, fraction: float, seed: int):
    """Disjoint per-class stratified (train, dev) subsets of ``ds`` with a recorded digest."""
    if not 0 < fraction < 0.5:
        raise ValueError("dev fraction must be in (0, 0.5)")
    targets = np.asarray(dataset_targets(ds), dtype=np.int64)
    rng = np.random.default_rng(seed)
    dev: List[int] = []
    for c in sorted(set(targets.tolist())):
        loc = np.flatnonzero(targets == c)
        if len(loc) < 2:
            raise ValueError(f"class {c} has fewer than 2 samples: cannot hold out a dev set")
        n_dev = min(len(loc) - 1, max(1, int(round(len(loc) * fraction))))
        dev.extend(map(int, rng.choice(loc, size=n_dev, replace=False)))
    dev = sorted(dev)
    mask = np.ones(len(ds), dtype=bool)
    mask[dev] = False
    train = np.flatnonzero(mask).astype(int).tolist()
    assert set(train).isdisjoint(dev) and len(train) + len(dev) == len(ds)
    digest = hashlib.sha256(np.asarray(dev, dtype="<i8").tobytes()).hexdigest()
    # Avalanche training transforms may augment: evaluate the hold-out with the eval transform.
    dev_ds = Subset(ds.eval(), dev) if hasattr(ds, "eval") and callable(ds.eval) else Subset(ds, dev)
    return Subset(ds, train), dev_ds, {"train": len(train), "dev": len(dev), "dev_index_sha256": digest}


# ------------------------------------------------------------------------------ builders
def _import_avalanche():
    try:
        import avalanche
        from avalanche.benchmarks.classic import CORe50, SplitCIFAR10, SplitCIFAR100
    except Exception as exc:                                    # pragma: no cover - environment dependent
        raise RuntimeError("this benchmark needs avalanche-lib==0.6.0 (see requirements.txt)") from exc
    return avalanche, SplitCIFAR100, SplitCIFAR10, CORe50


def _eval_sets(train_exps, test_exps):
    """One evaluation set per training experience (CORe50 NC has a single test experience)."""
    if len(test_exps) == len(train_exps):
        return [e.dataset for e in test_exps]
    if len(test_exps) != 1:
        raise RuntimeError("cannot align test experiences with training experiences")
    full = test_exps[0].dataset
    targets = dataset_targets(full)
    sets = []
    for exp in train_exps:
        classes = set(map(int, exp.classes_in_this_experience))
        chosen = [i for i, y in enumerate(targets) if y in classes]
        if not chosen:
            raise RuntimeError(f"no test samples for classes {classes}")
        sets.append(Subset(full, chosen))
    return sets


def _avalanche_stream(bench, seed, data_root):
    av, SplitCIFAR100, SplitCIFAR10, CORe50 = _import_avalanche()
    root = str(data_root)
    if bench.dataset == "cifar100":
        bm = SplitCIFAR100(n_experiences=bench.n_experiences, return_task_id=False, seed=seed, shuffle=True,
                           dataset_root=root)
    elif bench.dataset == "cifar10":
        bm = SplitCIFAR10(n_experiences=bench.n_experiences, return_task_id=False, seed=seed, shuffle=True,
                          dataset_root=root)
    elif bench.dataset == "core50":
        if not 0 <= seed <= 9:
            raise ValueError("CORe50 NC has 10 official runs: use seeds 0..9")
        bm = CORe50(scenario="nc", run=seed, object_lvl=True, mini=False, dataset_root=root)
    else:
        raise ValueError(bench.dataset)
    train_exps, test_exps = list(bm.train_stream), list(bm.test_stream)
    tag = {"cifar100": "split-cifar100-class-il", "cifar10": "split-cifar10-class-il",
           "core50": "core50-nc-full-128-object-level"}[bench.dataset]
    return av, train_exps, test_exps, tag


def _irregular_stream(bench, seed, data_root):
    """Merge 5-class Avalanche experiences into groups of 5, 15, 5, 15, ... classes.

    The class order is the one of the regular 10-experience stream of the same seed, so regular and
    irregular runs of a seed see exactly the same classes in the same order.
    """
    sizes = list(bench.classes_per_experience)
    av, SplitCIFAR100, _, _ = _import_avalanche()
    ref = SplitCIFAR100(n_experiences=10, return_task_id=False, seed=seed, shuffle=True, dataset_root=str(data_root))
    order = [int(c) for exp in ref.train_stream for c in exp.classes_in_this_experience]
    assert sorted(order) == list(range(100)), "invalid CIFAR-100 class order"
    fine = SplitCIFAR100(n_experiences=20, return_task_id=False, fixed_class_order=order, shuffle=False,
                         dataset_root=str(data_root))
    tr, te = list(fine.train_stream), list(fine.test_stream)
    train_sets, test_sets, classes, start = [], [], [], 0
    for size in sizes:
        end = start + size // 5
        train_sets.append(ConcatDataset([e.dataset for e in tr[start:end]]))
        test_sets.append(ConcatDataset([e.dataset for e in te[start:end]]))
        classes.append(sorted(int(c) for e in tr[start:end] for c in e.classes_in_this_experience))
        start = end
    return av, train_sets, test_sets, classes


class PermutedMNISTTask(Dataset):
    """One domain-incremental experience: shared labels, a fixed pixel permutation per experience."""

    def __init__(self, images, targets, permutation):
        if tuple(images.shape[1:]) != (28, 28) or permutation.numel() != 784:
            raise ValueError("expected raw 28x28 MNIST images and a permutation of 784 pixels")
        self.images, self.targets, self.permutation = images, targets, permutation.long()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        img = self.images[idx].reshape(-1)[self.permutation].reshape(1, 28, 28)
        return (img.float() / 255.0 - 0.1307) / 0.3081, int(self.targets[idx])


def _permuted_mnist(bench, seed, data_root):
    try:
        from torchvision.datasets import MNIST
    except ImportError as exc:                                  # pragma: no cover
        raise RuntimeError("Permuted MNIST needs torchvision (see requirements.txt)") from exc
    tr = MNIST(root=str(data_root), train=True, download=True)
    te = MNIST(root=str(data_root), train=False, download=True)
    train_sets, test_sets = [], []
    for t in range(bench.n_experiences):
        g = torch.Generator().manual_seed(1000003 + seed * 10007 + t)       # same permutation for train and test
        perm = torch.randperm(784, generator=g)
        train_sets.append(PermutedMNISTTask(tr.data, tr.targets, perm))
        test_sets.append(PermutedMNISTTask(te.data, te.targets, perm))
    return train_sets, test_sets


def _synthetic(bench, seed):
    """Random class prototypes + noise: a wiring check, never evidence about anything."""
    per_exp = bench.n_classes // bench.n_experiences
    g = torch.Generator().manual_seed(seed + 981)
    protos = torch.randn(bench.n_classes, *bench.input_shape, generator=g) * 0.65
    train, test, classes = [], [], []
    for t in range(bench.n_experiences):
        labels = torch.arange(t * per_exp, (t + 1) * per_exp)

        def make(n):
            y = labels.repeat_interleave(n)
            return TensorDataset(protos[y] + 0.3 * torch.randn(len(y), *bench.input_shape, generator=g), y)

        train.append(make(40))
        test.append(make(10))
        classes.append(labels.tolist())
    return train, test, classes


def build_data(bench, seed: int, data_root, dev_fraction: Optional[float] = None,
               max_train_per_class: Optional[int] = None, max_test_per_class: Optional[int] = None) -> DataBundle:
    """Training and evaluation experiences of ``bench`` for ``seed``."""
    exps = None
    if bench.dataset == "synthetic":
        train, test, classes = _synthetic(bench, seed)
        tag, version = "synthetic", "none"
    elif bench.dataset == "permuted_mnist":
        train, test = _permuted_mnist(bench, seed, data_root)
        classes = [list(range(10)) for _ in train]
        tag, version = "permuted-mnist-domain-il-no-task-id", "torchvision-MNIST"
    elif bench.stream == "irregular":
        av, train, test, classes = _irregular_stream(bench, seed, data_root)
        tag, version = "split-cifar100-irregular-class-il", av.__version__
    else:
        av, exps, test_exps, tag = _avalanche_stream(bench, seed, data_root)
        train = [e.dataset for e in exps]
        test = _eval_sets(exps, test_exps)
        classes = [sorted(int(c) for c in e.classes_in_this_experience) for e in exps]
        version = av.__version__

    if max_train_per_class is not None:
        train = [stratified_subset(d, max_train_per_class, seed + 101 * i) for i, d in enumerate(train)]
    if max_test_per_class is not None:
        test = [stratified_subset(d, max_test_per_class, seed + 101 * i + 5151) for i, d in enumerate(test)]

    dev_info = None
    if dev_fraction is not None:
        new_train, dev_sets, dev_info = [], [], []
        for i, d in enumerate(train):
            a, b, info = split_train_dev(d, dev_fraction, seed * 100003 + i * 1051 + 81)
            new_train.append(a)
            dev_sets.append(b)
            dev_info.append({"experience": i, **info})
        train, test, tag = new_train, dev_sets, tag + "-train-holdout-dev"
        exps = None                       # native strategies must not see the dev split as test data

    x0, _ = sample_xy(train[0][0])
    if not torch.is_tensor(x0):
        raise TypeError("dataset transforms must return tensors (check the Avalanche installation)")
    shape = tuple(x0.shape)
    if tuple(shape) != tuple(bench.input_shape):
        raise RuntimeError(f"{bench.key}: expected input shape {bench.input_shape}, got {shape}")
    return DataBundle(train, test, classes, shape, bench.n_classes, tag, version, exps, dev_info)


class IndexedDataset(Dataset):
    """``(x, y, gid)`` with a stream-unique image identifier ``gid = offset + index`` (for disjoint probe pools)."""

    def __init__(self, dataset, offset: int):
        self.dataset, self.offset = dataset, int(offset)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y = sample_xy(self.dataset[idx])
        return x, y, self.offset + int(idx)


def with_stream_ids(train_sets: Sequence[Dataset]) -> List[Dataset]:
    """Wrap every experience so that each image of the stream has a distinct identifier."""
    out, offset = [], 0
    for d in train_sets:
        out.append(IndexedDataset(d, offset))
        offset += len(d)
    return out


# ------------------------------------------------------------------------------- loading
def make_loader(dataset, batch_size: int, shuffle: bool, seed: int, num_workers: int = 0, pin: bool = False):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=g,
                      num_workers=num_workers, pin_memory=pin)


@torch.no_grad()
def eval_accuracy(model, dataset, device, batch_size: int = 256, num_workers: int = 0) -> float:
    model.eval()
    correct = total = 0
    for batch in make_loader(dataset, batch_size, False, 0, num_workers, pin=(device.type == "cuda")):
        x, y = sample_xy(batch)
        pred = model(x.to(device, non_blocking=True)).argmax(dim=-1)
        correct += int((pred == y.to(device, non_blocking=True).long()).sum())
        total += len(y)
    return correct / max(1, total)
