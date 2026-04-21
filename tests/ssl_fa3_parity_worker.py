import sys

import torch
from omegaconf import OmegaConf

from dinov2.train.ssl_meta_arch import SSLMetaArch


MODEL_SEED = 1337
BATCH_SEED = 2025
TEACHER_TEMP = 0.04


def make_cfg(config_path: str, attention_backend: str, scenario: str):
    cfg = OmegaConf.load(config_path)
    cfg.compute_precision.grad_scaler = False
    cfg.student.arch = "vit_small"
    cfg.student.attention_backend = attention_backend
    cfg.student.patch_size = 8
    cfg.student.drop_path_rate = 0.0
    cfg.student.drop_path_uniform = True
    cfg.student.layerscale = 1.0e-5
    cfg.student.ffn_layer = "mlp"
    cfg.student.block_chunks = 0
    cfg.student.num_register_tokens = 0
    cfg.student.qkv_bias = True
    cfg.student.proj_bias = True
    cfg.student.ffn_bias = True
    cfg.student.interpolate_antialias = False
    cfg.student.interpolate_offset = 0.1

    cfg.crops.global_crops_size = 16
    cfg.crops.local_crops_size = 8
    cfg.crops.local_crops_number = 2

    cfg.dino.loss_weight = 1.0
    cfg.dino.head_n_prototypes = 16
    cfg.dino.head_bottleneck_dim = 8
    cfg.dino.head_nlayers = 2
    cfg.dino.head_hidden_dim = 32
    cfg.dino.koleo_loss_weight = 0.0
    cfg.dino.kde_loss_weight = 0.0

    if scenario == "ibot":
        cfg.ibot.loss_weight = 1.0
        cfg.ibot.mask_sample_probability = 1.0
        cfg.ibot.mask_ratio_min_max = [0.25, 0.5]
    else:
        cfg.ibot.loss_weight = 0.0
        cfg.ibot.mask_sample_probability = 0.0
        cfg.ibot.mask_ratio_min_max = [0.0, 0.0]
    cfg.ibot.separate_head = False

    cfg.train.centering = "centering"
    return cfg


def make_synthetic_batch(cfg, scenario: str):
    batch_size = 2
    n_global_crops = 2
    n_local_crops = cfg.crops.local_crops_number

    torch.manual_seed(BATCH_SEED)
    torch.cuda.manual_seed_all(BATCH_SEED)

    collated_global_crops = torch.randn(
        batch_size * n_global_crops,
        3,
        cfg.crops.global_crops_size,
        cfg.crops.global_crops_size,
        dtype=torch.float16,
    )
    collated_local_crops = torch.randn(
        batch_size * n_local_crops,
        3,
        cfg.crops.local_crops_size,
        cfg.crops.local_crops_size,
        dtype=torch.float16,
    )
    if scenario == "ibot":
        patch_tokens = (cfg.crops.global_crops_size // cfg.student.patch_size) ** 2
        collated_masks = torch.tensor(
            [
                [True, False, False, True],
                [False, True, True, False],
                [True, True, False, False],
                [False, False, True, True],
            ],
            dtype=torch.bool,
        )
        mask_indices_list = collated_masks.flatten().nonzero().flatten()
        masks_weight = (
            (1 / collated_masks.sum(-1).clamp(min=1.0))
            .unsqueeze(-1)
            .expand_as(collated_masks)[collated_masks]
            .to(dtype=torch.float32)
        )
    else:
        patch_tokens = (cfg.crops.global_crops_size // cfg.student.patch_size) ** 2
        collated_masks = torch.zeros(batch_size * n_global_crops, patch_tokens, dtype=torch.bool)
        mask_indices_list = torch.empty(0, dtype=torch.long)
        masks_weight = torch.empty(0, dtype=torch.float32)

    return {
        "collated_global_crops": collated_global_crops,
        "collated_local_crops": collated_local_crops,
        "collated_masks": collated_masks,
        "mask_indices_list": mask_indices_list,
        "masks_weight": masks_weight,
        "upperbound": int(mask_indices_list.numel()),
        "n_masked_patches": torch.tensor([mask_indices_list.numel()], dtype=torch.long),
    }


def collect_named_tensors(named_params):
    tensors = {}
    for name, param in named_params:
        tensors[name] = param.detach().float().cpu().clone()
    return tensors


def main():
    config_path, backend, scenario, output_path = sys.argv[1:5]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for SSL parity worker")

    torch.manual_seed(MODEL_SEED)
    torch.cuda.manual_seed_all(MODEL_SEED)

    cfg = make_cfg(config_path, backend, scenario)
    model = SSLMetaArch(cfg)
    model.cuda()
    model.student.to(dtype=torch.float16)
    model.teacher.to(dtype=torch.float16)
    model.need_to_synchronize_fsdp_streams = False
    model.train()

    initial_student = collect_named_tensors(model.student.named_parameters())
    images = make_synthetic_batch(cfg, scenario)
    loss_dict = model.forward_backward(images, teacher_temp=TEACHER_TEMP)

    grads = {}
    for name, param in model.student.named_parameters():
        if param.grad is not None:
            grads[name] = param.grad.detach().float().cpu().clone()

    result = {
        "initial_student": initial_student,
        "loss_dict": {k: v.detach().float().cpu().clone() for k, v in loss_dict.items()},
        "grads": grads,
    }
    torch.save(result, output_path)


if __name__ == "__main__":
    main()
