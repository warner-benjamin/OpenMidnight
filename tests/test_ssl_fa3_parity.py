import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "dinov2" / "configs" / "ssl_default_config.yaml"


def _runtime_import_works(import_stmt: str) -> bool:
    probe = subprocess.run(
        [sys.executable, "-c", import_stmt],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    return probe.returncode == 0


def _has_xformers_runtime() -> bool:
    return _runtime_import_works("from xformers.ops import fmha")


def _has_flash_attn_runtime() -> bool:
    return _runtime_import_works("from flash_attn_interface import flash_attn_func, flash_attn_varlen_func")


def _run_ssl_subprocess(backend: str, scenario: str, output_path: Path):
    env = os.environ.copy()
    if backend == "fa3":
        env["XFORMERS_DISABLED"] = "1"
    else:
        env.pop("XFORMERS_DISABLED", None)

    return subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.ssl_fa3_parity_worker",
            str(CONFIG_PATH),
            backend,
            scenario,
            str(output_path),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )


def _assert_named_tensors_close(lhs, rhs, *, rtol: float, atol: float):
    assert lhs.keys() == rhs.keys()
    for name in lhs:
        torch.testing.assert_close(lhs[name], rhs[name], rtol=rtol, atol=atol, msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SSL FA3 parity test")
@pytest.mark.skipif(not _has_xformers_runtime(), reason="xFormers runtime required for memeff baseline")
@pytest.mark.skipif(not _has_flash_attn_runtime(), reason="flash_attn_interface runtime required for FA3 parity")
def test_ssl_forward_backward_parity_memeff_vs_fa3():
    with TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        memeff_path = tmpdir_path / "memeff.pt"
        fa3_path = tmpdir_path / "fa3.pt"

        memeff_run = _run_ssl_subprocess("memeff", "dino", memeff_path)
        assert memeff_run.returncode == 0, memeff_run.stderr or memeff_run.stdout

        fa3_run = _run_ssl_subprocess("fa3", "dino", fa3_path)
        assert fa3_run.returncode == 0, fa3_run.stderr or fa3_run.stdout

        memeff = torch.load(memeff_path, map_location="cpu")
        fa3 = torch.load(fa3_path, map_location="cpu")

    _assert_named_tensors_close(memeff["initial_student"], fa3["initial_student"], rtol=0.0, atol=0.0)
    _assert_named_tensors_close(memeff["loss_dict"], fa3["loss_dict"], rtol=1e-3, atol=1e-4)
    _assert_named_tensors_close(memeff["grads"], fa3["grads"], rtol=1e-2, atol=5e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SSL FA3 parity test")
@pytest.mark.skipif(not _has_xformers_runtime(), reason="xFormers runtime required for memeff baseline")
@pytest.mark.skipif(not _has_flash_attn_runtime(), reason="flash_attn_interface runtime required for FA3 parity")
def test_ssl_forward_backward_parity_memeff_vs_fa3_with_ibot():
    with TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        memeff_path = tmpdir_path / "memeff_ibot.pt"
        fa3_path = tmpdir_path / "fa3_ibot.pt"

        memeff_run = _run_ssl_subprocess("memeff", "ibot", memeff_path)
        assert memeff_run.returncode == 0, memeff_run.stderr or memeff_run.stdout

        fa3_run = _run_ssl_subprocess("fa3", "ibot", fa3_path)
        assert fa3_run.returncode == 0, fa3_run.stderr or fa3_run.stdout

        memeff = torch.load(memeff_path, map_location="cpu")
        fa3 = torch.load(fa3_path, map_location="cpu")

    _assert_named_tensors_close(memeff["initial_student"], fa3["initial_student"], rtol=0.0, atol=0.0)
    _assert_named_tensors_close(memeff["loss_dict"], fa3["loss_dict"], rtol=3e-3, atol=5e-4)
    _assert_named_tensors_close(memeff["grads"], fa3["grads"], rtol=2e-2, atol=1e-3)
