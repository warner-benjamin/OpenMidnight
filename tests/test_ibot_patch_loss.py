import torch

from dinov2.loss import ibot_patch_loss as ibot_patch_loss_mod


def test_ibot_loss_falls_back_when_xformers_cross_entropy_is_missing(monkeypatch):
    class FakeOps:
        pass

    monkeypatch.setattr(ibot_patch_loss_mod, "_XFORMERS_CROSS_ENTROPY", None)
    monkeypatch.setattr(ibot_patch_loss_mod.importlib, "import_module", lambda name: FakeOps())

    teacher = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=torch.float32)
    student = torch.tensor([[0.2, -0.1], [0.5, 0.4]], dtype=torch.float32)

    loss = ibot_patch_loss_mod.lossfunc(teacher, student, temp=0.1)
    expected = torch.sum(teacher * torch.log_softmax(student / 0.1, dim=-1), dim=-1)
    torch.testing.assert_close(loss, expected)


def test_ibot_loss_honors_xformers_disabled_env(monkeypatch):
    def fail_import(_name):
        raise AssertionError("xformers import should be skipped")

    monkeypatch.setattr(ibot_patch_loss_mod, "_XFORMERS_CROSS_ENTROPY", None)
    monkeypatch.setenv("XFORMERS_DISABLED", "1")
    monkeypatch.setattr(ibot_patch_loss_mod.importlib, "import_module", fail_import)

    teacher = torch.tensor([[0.4, 0.6]], dtype=torch.float32)
    student = torch.tensor([[0.1, -0.2]], dtype=torch.float32)

    loss = ibot_patch_loss_mod.lossfunc(teacher, student, temp=0.2)
    expected = torch.sum(teacher * torch.log_softmax(student / 0.2, dim=-1), dim=-1)
    torch.testing.assert_close(loss, expected)


def test_ibot_loss_env_override_ignores_cached_xformers_cross_entropy(monkeypatch):
    def fail_cached_cross_entropy(*_args, **_kwargs):
        raise AssertionError("cached xformers CE should be ignored")

    monkeypatch.setenv("XFORMERS_DISABLED", "1")
    monkeypatch.setattr(ibot_patch_loss_mod, "_XFORMERS_CROSS_ENTROPY", fail_cached_cross_entropy)

    teacher = torch.tensor([[0.7, 0.3]], dtype=torch.float32)
    student = torch.tensor([[0.4, -0.5]], dtype=torch.float32)

    loss = ibot_patch_loss_mod.lossfunc(teacher, student, temp=0.3)
    expected = torch.sum(teacher * torch.log_softmax(student / 0.3, dim=-1), dim=-1)
    torch.testing.assert_close(loss, expected)
