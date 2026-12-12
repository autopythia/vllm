# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm Mamba-style Triton kernels shared across GDN / Mamba / KDA models."""

from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

logger = init_logger(__name__)


def _has_mamba_style_cache(runner: "GPUModelRunner") -> bool:
    from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs

    for group in runner.kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = spec.first_spec
        if isinstance(spec, MambaSpec):
            return True
    return False


def _warm_batch_memcpy_kernel(device: torch.device) -> None:
    """Warm the Mamba prefix-cache state copy specialization."""
    from vllm.v1.worker.mamba_utils import batch_memcpy

    src = torch.empty(1024, dtype=torch.uint8, device=device)
    dst = torch.empty_like(src)
    batch_memcpy(
        torch.tensor([src.data_ptr()], dtype=torch.uint64, device=device),
        torch.tensor([dst.data_ptr()], dtype=torch.uint64, device=device),
        # Keep this int32: Triton's compile key includes pointer element dtypes,
        # and the production prefix-cache path passes an int32 sizes tensor.
        torch.tensor([src.numel()], dtype=torch.int32, device=device),
    )
    logger.info("Warmed Mamba batch_memcpy_kernel.")


def _warm_glm53_triton_kernels(device: torch.device) -> None:
    """Warm GLM-5.3 / Mamba hybrid Triton kernels that otherwise JIT on first live request."""
    warmed: list[str] = []
    # 1. _fill_num_accepted_kernel (MTP / Mamba hybrid state update)
    try:
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
            _fill_num_accepted_kernel,
        )

        for dt in (torch.int32, torch.int64):
            idx = torch.zeros(1, dtype=dt, device=device)
            acc = torch.ones(1, dtype=torch.int32, device=device)
            _fill_num_accepted_kernel[(1,)](idx, acc, 1)
        warmed.append("_fill_num_accepted_kernel")
    except Exception:
        pass

    # 2 & 3. kpool tail seed & expand_pools_and_append_tail (GLM-5.3 DSA indexer)
    try:
        from vllm.models.glm5next.nvidia.ops.kpool_compress import (
            INDEX_HEAD_DIM,
            expand_pools_and_append_tail,
            kpool_seed_tail_cache,
        )

        kpool = 4
        tail_kv = torch.zeros(
            (4, 2, kpool, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device
        )
        key = torch.zeros((4, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device)
        gscore = torch.zeros((4,), dtype=torch.float32, device=device)
        for dt in (torch.int32, torch.int64):
            tslot = torch.arange(4, dtype=dt, device=device)
            kpool_seed_tail_cache(tail_kv, key, gscore, tslot, kpool, INDEX_HEAD_DIM)
        warmed.append("_kpool_tail_seed_kernel")

        for dt in (torch.int32, torch.int64):
            pids = torch.zeros((1, 512), dtype=torch.int32, device=device)
            slens = torch.tensor([2048], dtype=dt, device=device)
            expand_pools_and_append_tail(pids, slens, kpool)
        warmed.append("_expand_pools_and_append_tail_kernel")
    except Exception:
        pass

    # 4. _fill_outside_rows_kernel (sparse indexer prefill mask)
    try:
        from vllm.models.glm5next.nvidia.sparse_indexer import (
            _fill_outside_rows_kernel,
        )

        logits = torch.zeros((1, 2048), dtype=torch.float32, device=device)
        r_start = torch.zeros((1,), dtype=torch.int32, device=device)
        r_end = torch.tensor([1024], dtype=torch.int32, device=device)
        _fill_outside_rows_kernel[(1,)](
            logits, logits.stride(0), r_start, r_end, logits.shape[1], BLOCK=1024
        )
        warmed.append("_fill_outside_rows_kernel")
    except Exception:
        pass

    # 5. _quant_fp8_packed_kernel (small-M FP8 packed quantizer)
    try:
        from vllm.model_executor.layers.quantization.utils import (
            fp8_quant_packed_small_m as fp8_sm,
        )

        if fp8_sm.enabled():
            for k_dim in (5120, 4096, 2048, 1536):
                x = torch.zeros((1, k_dim), dtype=torch.bfloat16, device=device)
                if fp8_sm.usable(x, 128, None):
                    fp8_sm.quant_into(x, 128)
            warmed.append("_quant_fp8_packed_kernel")
    except Exception:
        pass

    if warmed:
        logger.info("Warmed GLM-5.3/Mamba Triton kernels: %s", ", ".join(warmed))


@torch.inference_mode()
def mamba_triton_warmup(runner: "GPUModelRunner") -> None:
    """Warm prefix-cache memcpy for every Mamba-style KV cache group."""
    device = runner.device
    if device.type != "cuda":
        return
    if not _has_mamba_style_cache(runner):
        return
    _warm_batch_memcpy_kernel(device)
    _warm_glm53_triton_kernels(device)
