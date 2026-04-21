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


@pytest.fixture(scope="module")
def parity_runtime_prereqs():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SSL FA3 parity test")
    if not _has_xformers_runtime():
        pytest.skip("xFormers runtime required for memeff baseline")
    if not _has_flash_attn_runtime():
        pytest.skip("flash_attn_interface runtime required for FA3 parity")


def _assert_named_tensors_close(lhs, rhs, *, rtol: float, atol: float):
    assert lhs.keys() == rhs.keys()
    for name in lhs:
        torch.testing.assert_close(lhs[name], rhs[name], rtol=rtol, atol=atol, msg=name)


@pytest.mark.parametrize(
    ("scenario", "loss_rtol", "loss_atol", "grad_rtol", "grad_atol"),
    [
        ("dino", 1e-3, 1e-4, 1e-2, 5e-4),
        ("ibot", 3e-3, 5e-4, 2e-2, 1e-3),
    ],
)
def test_ssl_forward_backward_parity_memeff_vs_fa3(
    parity_runtime_prereqs,
    scenario,
    loss_rtol: float,
    loss_atol: float,
    grad_rtol: float,
    grad_atol: float,
):
    with TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        memeff_path = tmpdir_path / f"memeff_{scenario}.pt"
        fa3_path = tmpdir_path / f"fa3_{scenario}.pt"

        memeff_run = _run_ssl_subprocess("memeff", scenario, memeff_path)
        assert memeff_run.returncode == 0, memeff_run.stderr or memeff_run.stdout

        fa3_run = _run_ssl_subprocess("fa3", scenario, fa3_path)
        assert fa3_run.returncode == 0, fa3_run.stderr or fa3_run.stdout

        memeff = torch.load(memeff_path, map_location="cpu", weights_only=True)
        fa3 = torch.load(fa3_path, map_location="cpu", weights_only=True)

    _assert_named_tensors_close(memeff["initial_student"], fa3["initial_student"], rtol=0.0, atol=0.0)
    _assert_named_tensors_close(memeff["loss_dict"], fa3["loss_dict"], rtol=loss_rtol, atol=loss_atol)
    _assert_named_tensors_close(memeff["grads"], fa3["grads"], rtol=grad_rtol, atol=grad_atol)
