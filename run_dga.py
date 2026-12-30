"""Run all PLL baselines on the DGA unreliable partial-label dataset.

Usage:
    python run_dga.py                 # run all methods, 5 seeds each
    python run_dga.py --epochs 50     # quick smoke test with fewer epochs
    python run_dga.py --only vi-pll   # run only one method

Output is written to results/dga_summary.csv and printed as a mean±std table
matching the format in the paper.
"""

from __future__ import annotations

# torch.compile requires MSVC cl.exe on Windows; the inductor backend fails
# when no C++ compiler is available. Disable eager-compilation globally so
# we don't have to wrap every .compile() call individually.
import os as _os

_os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import argparse
import csv
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Type

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

import partial_label_learning.methods as rw
from partial_label_learning.methods.dvclr_recovery import recover_candidates
from models.model_util import create_model, get_device, get_model_arch
from partial_label_learning.pll_classifier_base import PllBaseClassifier


# ---------------------------------------------------------------------------
# 0. Split aliases — accept Chinese / English / abbreviated names
# ---------------------------------------------------------------------------

# user_input → (display_name_for_logging, subfolder_on_disk, file_prefix)
_SPLIT_RESOLVER: Dict[str, Tuple[str, str]] = {
    # Chinese names (what's actually on disk)
    "全部数据集": ("全部数据集", "DGA_unreliable"),
    "保留真实标签": ("保留真实标签", "DGA_covered"),
    # English aliases
    "unreliable": ("全部数据集", "DGA_unreliable"),
    "covered":    ("保留真实标签", "DGA_covered"),
    # Task aliases from the paper
    "upll": ("全部数据集", "DGA_unreliable"),
    "pll":  ("保留真实标签", "DGA_covered"),
}


def resolve_split(raw: str) -> Tuple[str, str, str]:
    """Map any accepted split name → (display_name, subfolder, file_prefix)."""
    if raw is None:
        raw = "全部数据集"
    # Exact first, case-insensitive fallback
    for key in _SPLIT_RESOLVER:
        if key == raw or key.lower() == raw.strip().lower():
            subfolder, prefix = _SPLIT_RESOLVER[key]
            return key, subfolder, prefix
    raise SystemExit(
        f"Unknown split '{raw}'. Accepted names: "
        + ", ".join(f"'{k}'→{v[0]}" for k, v in _SPLIT_RESOLVER.items())
    )


# ---------------------------------------------------------------------------
# 1. Dataset loading
# ---------------------------------------------------------------------------

CLASS_NAMES: List[str] = ["ND", "PD", "D1", "D2", "T1", "T2", "T3"]
CLASS_TO_INDEX: Dict[str, int] = {c: i for i, c in enumerate(CLASS_NAMES)}
FEATURE_COLS: List[str] = ["H2", "CH4", "C2H6", "C2H4", "C2H2"]


def load_dga_split(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one DGA CSV split.

    Returns:
        x: (N, 5) float64 feature matrix (gas concentrations).
        y_cand: (N, 7) int one-hot candidate set (0/1).
        y_true: (N,) int true class index (0..6).
    """
    x_list: List[List[float]] = []
    cand_list: List[List[int]] = []
    true_list: List[int] = []

    with open(csv_path, "r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            # Features
            x_list.append([float(row[c]) for c in FEATURE_COLS])

            # True label (only used for offline evaluation, NOT training)
            origin = row["origin"].strip()
            if origin not in CLASS_TO_INDEX:
                raise ValueError(
                    f"Unknown origin label '{origin}' in {csv_path}"
                )
            true_list.append(CLASS_TO_INDEX[origin])

            # Candidate set: one-hot from pipe-separated string
            cand_str = row["candidate_set"].strip()
            cand_vec = [0] * len(CLASS_NAMES)
            if cand_str:
                for token in cand_str.split("|"):
                    token = token.strip()
                    if not token:
                        continue
                    if token not in CLASS_TO_INDEX:
                        raise ValueError(
                            f"Unknown candidate label '{token}' in {csv_path}"
                        )
                    cand_vec[CLASS_TO_INDEX[token]] = 1
            if sum(cand_vec) == 0:
                raise ValueError(
                    f"Empty candidate set in {csv_path}: {row}"
                )
            cand_list.append(cand_vec)

    return (
        np.array(x_list, dtype=np.float64),
        np.array(cand_list, dtype=np.int64),
        np.array(true_list, dtype=np.int64),
    )


def load_dga_dataset(
    root: Path, subfolder: str, file_prefix: str,
) -> Dict[str, np.ndarray]:
    """Load train/val/test from a DGA data folder."""
    folder = root / subfolder
    splits = {}
    for phase, file_suffix in [
        ("train", "train"),
        ("val", "val"),
        ("test", "test"),
    ]:
        csv_path = folder / f"{file_prefix}_{file_suffix}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing CSV: {csv_path}")
        x, y_cand, y_true = load_dga_split(csv_path)
        splits[f"x_{phase}"] = x
        splits[f"y_cand_{phase}"] = y_cand
        splits[f"y_true_{phase}"] = y_true
    return splits


# ---------------------------------------------------------------------------
# 2. Experiment runners
# ---------------------------------------------------------------------------

# Algorithm registry: name -> class + ViPLL-style (lmbd, prior) if needed.
# lmbd/prior only affect ViPLL / ViAblation; other methods ignore **kwargs.
ALGO_REGISTRY: List[Tuple[str, Type[PllBaseClassifier], float, float]] = [
    ("pl-knn-2005", rw.PlKnn,         0.0, 0.0),
    ("pl-knn-dvclr", rw.PlKnnDvclr,   0.0, 0.0),
    ("proden-2020",  rw.Proden,       0.0, 0.0),
    ("cavl-2021",    rw.Cavl,         0.0, 0.0),
    ("valen-2021",   rw.Valen,        0.0, 0.0),
    ("pico-2022",    rw.PiCO,         0.0, 0.0),
    ("pop-2023",     rw.Pop,          0.0, 0.0),
    ("crosel-2024",  rw.CroSel,       0.0, 0.0),
    ("cel-2025",     rw.Cel,          0.0, 0.0),
    ("vi-pll",       rw.ViPll,        0.5, 0.0),   # PLL + weak prior
]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_one_seed(
    algo_cls: Type[PllBaseClassifier],
    x_train: np.ndarray,
    y_cand_train: np.ndarray,
    y_true_test: np.ndarray,
    x_test: np.ndarray,
    x_val: np.ndarray,
    y_true_val: np.ndarray,
    seed: int,
    num_epoch: int,
    lmbd: float = 0.0,
    prior: float = 0.0,
    use_best: bool = True,
    dvclr: bool = False,
) -> Tuple[float, float, int]:
    """Train once with a fixed seed. Best-epoch selection via val split.

    When ``use_best=True`` (default) we register an epoch callback that
    evaluates on the held-out val split after *every* training epoch. After
    the full fit we retrain a FRESH classifier up to the best epoch only
    whenever that epoch is strictly earlier than ``num_epoch-1`` and
    improves either val accuracy OR macro-F1. Returns
    (test_acc, test_macro_f1, best_epoch).
    """

    _seed_everything(seed)

    # Feature normalisation fit on TRAIN only (min-max).
    x_min = np.min(x_train, axis=0)
    x_max = np.max(x_train, axis=0)
    diff = np.clip(x_max - x_min, a_min=1e-10, a_max=None)
    x_train_n = ((x_train - x_min) / diff).astype(np.float32)
    x_val_n   = ((x_val   - x_min) / diff).astype(np.float32)
    x_test_n  = ((x_test  - x_min) / diff).astype(np.float32)
    y_cand_train = y_cand_train.astype(np.float32)

    # Optional DVCLR candidate recovery on ORIGINAL concentrations.
    x_min_raw = np.min(x_train, axis=0)
    x_max_raw = np.max(x_train, axis=0)
    diff_raw = np.clip(x_max_raw - x_min_raw, a_min=1e-10, a_max=None)
    if dvclr:
        x_raw = (x_train_n * diff_raw + x_min_raw).astype(np.float32)
        y_cand_train = recover_candidates(
            x_raw, y_cand_train,
            tau_anchor=0.7, tau_margin_rel=0.0, max_add=2,
            seed=seed,
        )

    device = get_device()
    model_type = get_model_arch(algo_cls.__name__.lower())

    best_epoch_dict: "dict[int, tuple[float, float]]" = {}

    def _make_clf() -> PllBaseClassifier:
        _seed_everything(seed)
        rng = np.random.Generator(np.random.PCG64(seed))
        model = create_model(model_type, y_cand_train.shape[1],
                             x_train_n.shape[1:])
        model.to(device)
        try:
            model.compile()
        except Exception:  # noqa: BLE001
            pass
        clf = algo_cls(
            rng=rng, debug=False, model=model, device=device,
            lmbd=lmbd, prior=prior,
        )
        if hasattr(clf, "set_minmax"):
            clf.set_minmax(x_min, x_max)
        clf.num_epoch = num_epoch
        return clf

    clf = _make_clf()
    if use_best and hasattr(clf, "register_epoch_callback"):
        def _epoch_cb(epoch: int, _clf: PllBaseClassifier) -> None:
            pred_v = _clf.predict(x_val_n).pred
            a = accuracy_score(y_true_val, pred_v)
            f = f1_score(y_true_val, pred_v, average="macro",
                         zero_division=0)
            best_epoch_dict[epoch] = (float(a), float(f))
        clf.register_epoch_callback(_epoch_cb)

    clf.fit(x_train_n, y_cand_train)

    # Choose best epoch -------------------------------------------------
    best_epoch = num_epoch - 1
    if use_best and best_epoch_dict:
        curr_best_acc, curr_best_f1 = -1.0, -1.0
        for ep in sorted(best_epoch_dict.keys()):
            a, f = best_epoch_dict[ep]
            if a > curr_best_acc or f > curr_best_f1:
                curr_best_acc, curr_best_f1 = a, f
                best_epoch = ep

    # Retrain fresh clf up to best_epoch (inclusive) if needed ---------
    if use_best and best_epoch != num_epoch - 1:
        clf = _make_clf()
        clf.num_epoch = best_epoch + 1
        clf.fit(x_train_n, y_cand_train)

    pred = clf.predict(x_test_n).pred
    acc = accuracy_score(y_true_test, pred)
    mf1 = f1_score(y_true_test, pred, average="macro", zero_division=0)
    return acc, mf1, best_epoch


def run_algorithm(
    algo_cls: Type[PllBaseClassifier],
    name: str,
    lmbd: float,
    prior: float,
    data: Dict[str, np.ndarray],
    seeds: List[int],
    num_epoch: int,
    use_best: bool = True,
    dvclr: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one algorithm over several seeds.

    Returns (accs, f1s, best_epochs), each shape (len(seeds),).
    """

    accs, f1s, best_eps = [], [], []
    for s in seeds:
        try:
            acc, mf1, be = run_one_seed(
                algo_cls=algo_cls,
                x_train=data["x_train"],
                y_cand_train=data["y_cand_train"],
                y_true_test=data["y_true_test"],
                x_test=data["x_test"],
                x_val=data["x_val"],
                y_true_val=data["y_true_val"],
                seed=s,
                num_epoch=num_epoch,
                lmbd=lmbd,
                prior=prior,
                use_best=use_best,
                dvclr=dvclr,
            )
        except Exception as exc:  # noqa: BLE001 -- surface failures clearly
            print(f"  [seed {s}] FAILED: {exc}", file=sys.stderr)
            acc, mf1, be = float("nan"), float("nan"), -1
        accs.append(acc)
        f1s.append(mf1)
        best_eps.append(be)
        print(f"  [seed {s}] acc={acc*100:.2f}%  macroF1={mf1*100:.2f}%  best_ep={be}")
    return np.array(accs), np.array(f1s), np.array(best_eps)


# ---------------------------------------------------------------------------
# 3. Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PLL baselines on the DGA unreliable dataset."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Root folder containing the two DGA subfolders.",
    )
    parser.add_argument(
        "--dataset", "--split",
        dest="split",
        type=str,
        default="upll",
        help=(
            "Dataset to run: upll / 全部数据集 or pll / 保留真实标签. "
            "Also accepts unreliable / covered (default: upll)."
        ),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 52, 62, 72, 82],
        help="Random seeds (default: 42 52 62 72 82).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="Number of training epochs (default 200; val-set best-epoch selection enabled).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Run only the given algo name, e.g. 'vi-pll'.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write results/dga_summary.csv.",
    )
    parser.add_argument(
        "--dvclr",
        action="store_true",
        help=(
            "Wrap every baseline with DVCLR candidate-label recovery. "
            "Each method's input candidate set is replaced by the "
            "DVCLR-recovered version before fit()."
        ),
    )
    parser.add_argument(
        "--no-best",
        action="store_true",
        help=(
            "Disable val-set best-epoch selection. Train for exactly "
            "--epochs rounds, predict with the final-epoch weights "
            "(matches original behaviour before the best-epoch patch)."
        ),
    )
    args = parser.parse_args()

    # Load data -----------------------------------------------------------
    display_name, subfolder, file_prefix = resolve_split(args.split)
    print(f"Loading DGA split '{display_name}' from {args.data_root}")
    data = load_dga_dataset(args.data_root, subfolder, file_prefix)
    print(
        f"  train {data['x_train'].shape[0]} | "
        f"val {data['x_val'].shape[0]} | "
        f"test {data['x_test'].shape[0]} | "
        f"classes={len(CLASS_NAMES)} | "
        f"feature_dim={data['x_train'].shape[1]}"
    )

    # Select algorithms ---------------------------------------------------
    if args.only is not None:
        algo_list = [
            entry for entry in ALGO_REGISTRY if entry[0] == args.only
        ]
        if not algo_list:
            raise SystemExit(
                f"Unknown algo '{args.only}'. "
                f"Known: {[a[0] for a in ALGO_REGISTRY]}"
            )
    else:
        algo_list = ALGO_REGISTRY

    # Run each algorithm --------------------------------------------------
    summary_rows: List[Dict[str, object]] = []
    for name, cls, lmbd, prior in algo_list:
        print(f"\n=== {name} ===")
        accs, f1s, best_eps = run_algorithm(
            algo_cls=cls,
            name=name,
            lmbd=lmbd,
            prior=prior,
            data=data,
            seeds=list(args.seeds),
            num_epoch=args.epochs,
            use_best=not args.no_best,
            dvclr=args.dvclr,
        )
        mean_acc = float(np.mean(accs))
        std_acc = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
        mean_f1 = float(np.mean(f1s))
        std_f1 = float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0
        print(
            f"  => Acc {mean_acc * 100:.2f} (± {std_acc * 100:.2f})  "
            f"Macro-F1 {mean_f1 * 100:.2f} (± {std_f1 * 100:.2f})"
        )
        summary_rows.append({
            "method": name,
            "mean_acc": f"{mean_acc * 100:.2f}",
            "std_acc": f"{std_acc * 100:.2f}",
            "mean_f1": f"{mean_f1 * 100:.2f}",
            "std_f1": f"{std_f1 * 100:.2f}",
            "formatted_acc": f"{mean_acc * 100:.2f} (± {std_acc * 100:.2f})",
            "formatted_f1": f"{mean_f1 * 100:.2f} (± {std_f1 * 100:.2f})",
            "raw_accs": ",".join(f"{a:.6f}" for a in accs),
            "raw_f1s": ",".join(f"{f:.6f}" for f in f1s),
        })

    # Print final table ---------------------------------------------------
    print("\n" + "=" * 72)
    print("RESULTS (test Accuracy %  |  Macro-F1 %)")
    print("=" * 72)
    header = f"{'Method':<15} {'Accuracy':<22} {'Macro-F1':<22}"
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(
            f"{row['method']:<15} {row['formatted_acc']:<22} "
            f"{row['formatted_f1']}"
        )

    # Save ----------------------------------------------------------------
    if not args.no_save:
        out_dir = Path(__file__).resolve().parent / "results"
        out_dir.mkdir(exist_ok=True)
        safe_name = "upll" if file_prefix == "DGA_unreliable" else "pll"
        out_path = out_dir / f"dga_summary_{safe_name}.csv"
        with open(out_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "method", "mean_acc", "std_acc",
                    "mean_f1", "std_f1",
                    "formatted_acc", "formatted_f1",
                    "raw_accs", "raw_f1s",
                ],
            )
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
