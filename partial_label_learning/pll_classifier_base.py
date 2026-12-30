""" Module for base PLL classifier. """

from abc import ABC, abstractmethod

import numpy as np
import torch
from tqdm import tqdm

from models.classifier_base import ClassifierBase
from partial_label_learning.result import SplitResult


class PllBaseClassifier(ABC):
    """ Base PLL classifier. """

    def __init__(
        self, rng: np.random.Generator, debug: bool,
        model: ClassifierBase, device: torch.device, **kwargs,
    ) -> None:
        self.rng = rng
        self.debug = debug
        self.model = model
        self.device = device
        self.loop_wrapper = tqdm if debug else (lambda x: x)
        self.num_epoch = 1001
        self.batch_size = 64
        self.kwargs = kwargs
        # Epoch-level val callback (set by run_dga.py when do_best=True).
        # Signature: cb(epoch, classifier_self) -> None
        self._epoch_end_callback = None
        # Per-epoch state (set by run_dga.py): val_x, val_y_true are kept
        # in run_dga.py; we just fire the hook with current epoch.
        self._epoch = -1

    def register_epoch_callback(self, cb) -> None:
        """Register a callback fired after each training epoch.

        Callback signature: ``cb(epoch: int, clf: PllBaseClassifier) -> None``.
        Setting ``None`` disables the hook. Does NOT affect the core fit
        logic — downstream classes continue to run their original epochs.
        """
        self._epoch_end_callback = cb

    def _fire_epoch_end(self, epoch: int) -> None:
        """Internal hook — called at the end of each training epoch."""
        self._epoch = epoch
        if self._epoch_end_callback is not None:
            self._epoch_end_callback(epoch, self)

    @abstractmethod
    def fit(
        self, inputs: np.ndarray, partial_targets: np.ndarray,
    ) -> SplitResult:
        """ Fits the model to the given inputs.

        Args:
            inputs (np.ndarray): The inputs.
            partial_targets (np.ndarray): The partial targets.

        Returns:
            SplitResult: The disambiguated targets.
        """

        raise NotImplementedError()

    @abstractmethod
    def predict(self, inputs: np.ndarray) -> SplitResult:
        """ Predict the labels.

        Args:
            inputs (np.ndarray): The inputs.

        Returns:
            SplitResult: The predictions.
        """

        raise NotImplementedError()
