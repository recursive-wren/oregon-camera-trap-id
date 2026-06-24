"""Tests for the --device resolution policy.

_choose_device is pure (the GPU availability is passed in), so the policy is testable without
torch installed or a real GPU.
"""

import pytest

from camera_trap_id.backbone import _choose_device


def test_auto_uses_the_gpu_when_available():
    assert _choose_device("auto", cuda_available=True) == "cuda"


def test_auto_falls_back_to_cpu_without_a_gpu():
    assert _choose_device("auto", cuda_available=False) == "cpu"


def test_explicit_cpu_is_cpu_either_way():
    assert _choose_device("cpu", cuda_available=True) == "cpu"
    assert _choose_device("cpu", cuda_available=False) == "cpu"


def test_explicit_cuda_with_a_gpu():
    assert _choose_device("cuda", cuda_available=True) == "cuda"


def test_explicit_cuda_without_a_gpu_fails_fast():
    # Asking for cuda on a host with no GPU is an error, not a silent (days-long) CPU fallback.
    with pytest.raises(SystemExit):
        _choose_device("cuda", cuda_available=False)


def test_an_unknown_device_is_rejected():
    with pytest.raises(SystemExit):
        _choose_device("gpu", cuda_available=True)
