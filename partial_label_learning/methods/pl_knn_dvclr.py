"""PlKnn + DVCLR candidate recovery (DVCLR-DGA paper, Section 2.5).

This class wraps PlKnn and replaces its input candidate set with the
DVCLR-recovered candidate set produced by ``dvclr_recovery.recover_candidates``.
Original PlKnn is preserved untouched — this is a NEW method registered
as ``pl-knn-dvclr``.

Usage from run_dga.py:
    python run_dga.py --only pl-knn-dvclr --dataset upll
"""

from typing import Optional

import numpy as np
import torch

from models.classifier_base import ClassifierBase
from partial_label_learning.methods.pl_knn_2005 import PlKnn
from partial_label_learning.methods.dvclr_recovery import recover_candidates
from partial_label_learning.pll_classifier_base import PllBaseClassifier
from partial_label_learning.result import SplitResult


class PlKnnDvclr(PllBaseClassifier):
    """PlKnn trained on DVCLR-recovered candidate sets."""

    def __init__(
        self, rng: np.random.Generator, debug: bool,
        model: ClassifierBase, device: torch.device, **kwargs,
    ) -> None:
        super().__init__(rng, debug, model, device, **kwargs)
        self._inner = PlKnn(rng=rng, debug=debug, model=model,
                            device=device, **kwargs)
        # run_dga.py sets these before calling fit so we can recover
        # original concentration values for DVCLR's dual-view construction.
        self._x_min: Optional[np.ndarray] = None
        self._x_max: Optional[np.ndarray] = None

    def set_minmax(self, x_min: np.ndarray, x_max: np.ndarray) -> None:
        """Called by run_dga.py after computing train-set min/max."""
        self._x_min = np.asarray(x_min, dtype=np.float32)
        self._x_max = np.asarray(x_max, dtype=np.float32)

    def _unscale(self, x_scaled: np.ndarray) -> np.ndarray:
        """Inverse of run_dga.py's min-max normalisation."""
        if self._x_min is None or self._x_max is None:
            return x_scaled.astype(np.float32)
        diff = np.maximum(self._x_max - self._x_min, 1e-10)
        return (x_scaled.astype(np.float32) * diff + self._x_min).astype(np.float32)

    def fit(
        self, inputs: np.ndarray, partial_targets: np.ndarray,
    ) -> SplitResult:
        # DVCLR recovery needs ORIGINAL concentration values for correct
        # dual-view (composition) construction.
        x_raw = self._unscale(inputs)
        recovered = recover_candidates(
            x_raw,
            partial_targets.astype(np.float32),
            tau_anchor=0.7,
            tau_margin_rel=0.0,
            max_add=2,
            seed=int(self.rng.integers(0, 2 ** 31)),
        )
        if self.debug:
            orig_size = float(partial_targets.sum(axis=1).mean())
            recov_size = float(recovered.sum(axis=1).mean())
            added = int((recovered - partial_targets > 0.5).any(axis=1).sum())
            print(
                f"    DVCLR: cand size {orig_size:.2f} -> {recov_size:.2f}; "
                f"{added}/{len(inputs)} samples augmented"
            )
        return self._inner.fit(inputs, recovered.astype(np.float32))

    def predict(self, inputs: np.ndarray) -> SplitResult:
        return self._inner.predict(inputs)
