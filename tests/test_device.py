import unittest
from unittest.mock import patch

import numpy as np
import torch

from damn.fit import (
    _resolve_device,
    choose_optimizer,
    fit_poisson_glm_adam,
    fit_poisson_glm_lbfgs,
)
from damn.sklearn import PoissonGLM


def _synth(seed=0, T=64, p=4, N=2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(T, p)).astype(np.float32)
    true_W = rng.normal(size=(p, N)).astype(np.float32) * 0.2
    true_b = rng.normal(size=(N,)).astype(np.float32) * 0.1
    lam = np.exp(np.clip(X @ true_W + true_b, -4, 4))
    Y = rng.poisson(lam).astype(np.float32)
    return X, Y


def _nll(W, b, X, Y):
    eta = np.clip(X @ W + b, a_min=None, a_max=8)
    return float(np.mean(np.exp(eta) - Y * eta))


def _fit_kwargs():
    return dict(
        alpha=1e-4,
        max_epochs=25,
        val_fraction=0.0,
        early_stopping="train",
        patience=10,
        print_every=100,
        seed=0,
    )


def _mps_runtime_ok():
    if getattr(torch.backends, "mps", None) is None or not torch.backends.mps.is_available():
        return False
    torch.zeros(1).to("mps")
    return True


class ResolveDeviceTests(unittest.TestCase):
    def test_auto_prefers_cuda_then_mps_then_cpu(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.backends.mps.is_available", return_value=True),
        ):
            self.assertEqual(_resolve_device(None).type, "cuda")
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=True),
        ):
            self.assertEqual(_resolve_device(None).type, "mps")
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=False),
        ):
            self.assertEqual(_resolve_device(None).type, "cpu")

    def test_explicit_cpu_cuda_mps(self):
        self.assertEqual(_resolve_device("cpu").type, "cpu")
        self.assertEqual(_resolve_device(torch.device("cpu")).type, "cpu")
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(_resolve_device("cuda").type, "cuda")
            self.assertEqual(_resolve_device(torch.device("cuda")).type, "cuda")
        with patch("torch.backends.mps.is_available", return_value=True):
            self.assertEqual(_resolve_device("mps").type, "mps")
            self.assertEqual(_resolve_device(torch.device("mps")).type, "mps")

    def test_unavailable_accelerator_raises(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA is not available"):
                _resolve_device("cuda")
        with patch("torch.backends.mps.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "MPS is not available"):
                _resolve_device("mps")


class CpuFitTests(unittest.TestCase):
    def test_lbfgs_and_adam_cpu_shapes_finite(self):
        X, Y = _synth()
        for fit in (fit_poisson_glm_lbfgs, fit_poisson_glm_adam):
            W, b, train_loss, *_ = fit(X, Y, device="cpu", **_fit_kwargs())
            self.assertEqual(W.shape, (X.shape[1], Y.shape[1]))
            self.assertEqual(b.shape, (Y.shape[1],))
            self.assertTrue(np.isfinite(W).all())
            self.assertTrue(np.isfinite(b).all())
            self.assertTrue(np.isfinite(train_loss).all())
            pred = np.exp(np.clip(X @ W + b, -8, 8))
            self.assertEqual(pred.shape, Y.shape)
            self.assertTrue(np.isfinite(pred).all())

    def test_adam_does_not_pin_memory_on_cpu(self):
        X, Y = _synth()
        with patch.object(torch.Tensor, "pin_memory", side_effect=AssertionError("pin_memory")):
            fit_poisson_glm_adam(X, Y, device="cpu", **_fit_kwargs())

    def test_poisson_glm_passes_device(self):
        X, Y = _synth()
        model = PoissonGLM(
            optimizer_type="lbfgs",
            alpha=1e-4,
            max_epochs=10,
            val_fraction=0.0,
            early_stopping="train",
            device="cpu",
            random_state=0,
        )
        model.fit(X, Y)
        pred = model.predict(X)
        self.assertEqual(pred.shape, Y.shape)
        self.assertTrue(np.isfinite(pred).all())

    def test_choose_optimizer_cpu_fallback(self):
        X, Y = _synth()
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=False),
        ):
            opt, batch_size = choose_optimizer(X, Y)
        self.assertEqual(opt, "lbfgs")
        self.assertIsNone(batch_size)


class MpsFitTests(unittest.TestCase):
    def setUp(self):
        if getattr(torch.backends, "mps", None) is None or not torch.backends.mps.is_available():
            self.skipTest("MPS is unavailable")

    def test_adam_does_not_pin_memory_on_mps(self):
        X, Y = _synth()
        with patch.object(torch.Tensor, "pin_memory", side_effect=AssertionError("pin_memory")):
            fit_poisson_glm_adam(X, Y, device="mps", **_fit_kwargs())

    def test_lbfgs_and_adam_mps_smoke(self):
        X, Y = _synth()
        for fit in (fit_poisson_glm_lbfgs, fit_poisson_glm_adam):
            W, b, train_loss, *_ = fit(X, Y, device="mps", **_fit_kwargs())
            self.assertEqual(W.shape, (X.shape[1], Y.shape[1]))
            self.assertTrue(np.isfinite(W).all() and np.isfinite(b).all())
            self.assertTrue(np.isfinite(train_loss).all())

    def test_cpu_mps_prediction_or_loss_close(self):
        self.assertTrue(_mps_runtime_ok())
        X, Y = _synth()
        for fit, rtol in ((fit_poisson_glm_lbfgs, 5e-2), (fit_poisson_glm_adam, 1.5e-1)):
            W_cpu, b_cpu, loss_cpu, *_ = fit(X, Y, device="cpu", **_fit_kwargs())
            W_mps, b_mps, loss_mps, *_ = fit(X, Y, device="mps", **_fit_kwargs())
            pred_cpu = np.exp(np.clip(X @ W_cpu + b_cpu, -8, 8))
            pred_mps = np.exp(np.clip(X @ W_mps + b_mps, -8, 8))
            try:
                np.testing.assert_allclose(pred_cpu, pred_mps, rtol=rtol, atol=rtol)
            except AssertionError:
                nll_cpu = _nll(W_cpu, b_cpu, X, Y)
                nll_mps = _nll(W_mps, b_mps, X, Y)
                scale = max(abs(nll_cpu), abs(nll_mps), 1e-8)
                self.assertLess(abs(nll_cpu - nll_mps) / scale, rtol)


if __name__ == "__main__":
    unittest.main()
