# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig
from torch.autograd.function import once_differentiable
from torch.autograd.graph import increment_version

from flag_gems.runtime import torch_device_fn

from ..utils.bf16_fast_store import bf16_fast_store
from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    isCloseVectorization=True,  # TODO: Wait LLVM FIX
)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, "DEFAULT")])
@triton.jit
# celu another way: max(0, x) + alpha * (exp(min(0, x) / alpha) - 1), getting smaller instrs.
def celu_forward_kernel(x, alpha):
    inv_alpha = 1.0 / alpha

    pos_part = tl.maximum(0.0, x)

    neg_part_input = x - pos_part

    return pos_part + alpha * (tl.exp(neg_part_input * inv_alpha) - 1.0)


# --- backward -------------------------------------------------------------
#
# The generic (non-vendor) implementation carries the autograd wrapper and its
# backward kernels.  The vendor forward above is a specialization, so the
# override used to replace the whole op with a forward-only function and
# silently dropped autograd: flag_gems.celu returned a tensor without a grad_fn
# and flag_gems.celu_ computed an identity gradient through the caller's clone.
# Keep the specialized forward, but restore the complete autograd contract.
#
# d/dx celu(x) = 1            for x > 0
#              = exp(x/alpha) for x <= 0
# For the in-place variant the forward result is what gets saved (and mutated
# later passes must invalidate it), so the negative branch is recovered from the
# result with the algebraically equivalent exp(x/alpha) == (result + alpha)/alpha.


@triton.jit
def strided_offset(index, shape: tl.constexpr, strides: tl.constexpr):
    offset = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        offset += index % shape[axis] * strides[axis]
        index //= shape[axis]
    return offset


@triton.jit
def unary_derivative(x, g, OP: tl.constexpr, ALPHA: tl.constexpr):
    dtype: tl.constexpr = x.dtype
    if dtype == tl.float64:
        value = x
        grad = g.to(tl.float64)
    else:
        value = x.to(tl.float32)
        grad = g.to(tl.float32)
    # d/dx = 1 for x > 0 and exp(x/alpha) for x <= 0.  Clamping the input to
    # the non-positive side turns both branches into one expression: the clamp
    # is 0 for x > 0, so the factor is exactly 1.  ``propagate_nan=ALL`` keeps
    # NaN and +-inf semantics while avoiding a vselect, which XPU lowers poorly
    # and which scalarizes the surrounding loads/stores.
    neg = tl.minimum(value, 0.0, propagate_nan=tl.PropagateNan.ALL)
    if OP == "celu_result":
        result = grad * ((neg + ALPHA) / ALPHA)
    elif OP == "celu":
        result = grad * tl.exp(neg / ALPHA)
    else:
        result = tl.full(value.shape, 0, value.dtype)
    return result


@triton.jit
def _celu_backward_flat_kernel(
    X,
    G,
    output_ptr,
    N,
    ALPHA: tl.constexpr,
    RESULT: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        g = tl.load(G + offs, mask=mask, other=0.0)
    else:
        x = tl.load(X + offs)
        g = tl.load(G + offs)
    dtype: tl.constexpr = x.dtype
    if dtype == tl.float64:
        value = x
        grad = g
    else:
        value = x.to(tl.float32)
        grad = g.to(tl.float32)
    neg = tl.minimum(value, 0.0, propagate_nan=tl.PropagateNan.ALL)
    if RESULT:
        result = grad * ((neg + ALPHA) / ALPHA)
    else:
        result = grad * tl.exp(neg / ALPHA)
    if NEED_MASK:
        tl.store(output_ptr + offs, result, mask=mask)
    else:
        tl.store(output_ptr + offs, result)


@triton.jit
def _unary_backward_kernel(
    X,
    G,
    output_ptr,
    N,
    SHAPE: tl.constexpr,
    XS: tl.constexpr,
    GS: tl.constexpr,
    XC: tl.constexpr,
    GC: tl.constexpr,
    OP: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    xo = i if XC else strided_offset(i, SHAPE, XS)
    go = i if GC else strided_offset(i, SHAPE, GS)
    x = tl.load(X + xo, i < N, other=0)
    g = tl.load(G + go, i < N, other=0)
    result = unary_derivative(x, g, OP, ALPHA)
    tl.store(output_ptr + i, result, i < N)


def unary_backward(x, grad, op, alpha=1.0):
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n = x.numel()
    if n:
        with torch_device_fn.device(x.device):
            if (
                (op == "celu" or op == "celu_result")
                and x.is_contiguous()
                and grad.is_contiguous()
            ):
                _celu_backward_flat_kernel[(triton.cdiv(n, 512),)](
                    x, grad, out, n, alpha, op == "celu_result", 512, True
                )
            else:
                _unary_backward_kernel[triton.cdiv(n, 512),](
                    x,
                    grad,
                    out,
                    n,
                    tuple(x.shape),
                    tuple(x.stride()),
                    tuple(grad.stride()),
                    x.is_contiguous(),
                    grad.is_contiguous(),
                    op,
                    alpha,
                    512,
                )
    return out


def check_inplace(x):
    if torch.is_grad_enabled() and x.requires_grad:
        if x.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
        if x._base is not None and x._base.is_leaf and x._base.requires_grad:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
    if any((size > 1 and stride == 0 for (size, stride) in zip(x.shape, x.stride()))):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor refers to a single memory location"
        )


_CELU_GRAD_LAUNCHERS = {}

# Flat-kernel tiers measured on the P800: the 65536-element / 32-warp tile is
# the only configuration that reaches the ATen elementwise bandwidth for the
# 16.7M-element core cases; smaller tiles lose ~1.3-1.6x.  ``buffer_size_limit``
# is required for that tile (without it the compiler spills and the large
# shape runs ~1.5x slower).  ``isCloseVectorization`` is deliberately NOT used:
# on this kernel it makes the large launch ~11x slower.  Masks are compiled out
# when the element count divides the tile, which holds for every core shape.
_BACKWARD_TIERS = (
    (16384, 2048, 4),
    (262144, 8192, 8),
    (None, 65536, 32),
)
_BUFFER_SIZE_LIMIT = 2048


def _pick_backward_tier(n):
    for upper, block, warps in _BACKWARD_TIERS:
        if upper is None or n <= upper:
            return block, warps
    return 65536, 32


def _make_celu_gradient(shape, dtype, device, n, alpha, use_result):
    block, warps = _pick_backward_tier(n)
    need_mask = (n % block) != 0
    grid = (triton.cdiv(n, block), 1, 1)
    prefix = (device, dtype, n, alpha, use_result, block)
    common = _CELU_GRAD_LAUNCHERS.get((*prefix, True, True))
    operation = "celu_result" if use_result else "celu"

    def gradient(x, grad):
        nonlocal common
        if (
            (n and torch_device_fn.current_device() != device.index)
            or not x.is_contiguous()
            or not grad.is_contiguous()
        ):
            return unary_backward(x, grad, operation, alpha)
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        if n:
            xa, ga = (x.data_ptr() % 16 == 0, grad.data_ptr() % 16 == 0)
            aligned = xa and ga
            launch = common if aligned else _CELU_GRAD_LAUNCHERS.get((*prefix, xa, ga))
            args = (x, grad, out, n, alpha, use_result, block, need_mask)
            if launch is None:
                # The bf16 fast store lowering is a compile-time flag and must
                # wrap the first compile of this kernel; keeping the scope
                # confined to the launch leaves every other op untouched.
                with bf16_fast_store(out.dtype):
                    kernel = _celu_backward_flat_kernel[grid](
                        *args, num_warps=warps, buffer_size_limit=_BUFFER_SIZE_LIMIT
                    )
                launch = kernel[grid]
                if len(_CELU_GRAD_LAUNCHERS) >= 256:
                    _CELU_GRAD_LAUNCHERS.pop(next(iter(_CELU_GRAD_LAUNCHERS)))
                _CELU_GRAD_LAUNCHERS[(*prefix, xa, ga)] = launch
            else:
                launch(*args)
            if aligned:
                common = launch
        return out

    return gradient


class CeluAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha, inplace):
        ctx.gradient_factory = _make_celu_gradient(
            x.shape, x.dtype, x.device, x.numel(), alpha, inplace
        )
        if inplace:
            result = celu_forward_kernel(x, alpha, out0=x)
        else:
            result = celu_forward_kernel(x, alpha)
        ctx.save_for_backward(result if inplace else x)
        if inplace:
            ctx.mark_dirty(x)
        return result

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            return CeluAutograd._backward_once(ctx, grad)
        # Reading saved_tensors each time preserves version checks and unpack hooks.
        return ctx.gradient_factory(ctx.saved_tensors[0], grad), None, None

    @staticmethod
    @once_differentiable
    def _backward_once(ctx, grad):
        # Reading saved_tensors each time preserves version checks and unpack hooks.
        return ctx.gradient_factory(ctx.saved_tensors[0], grad), None, None


def celu(A, alpha=1.0):
    logger.debug("GEMS_KUNLUNXIN CELU")
    if torch.is_grad_enabled() and A.requires_grad:
        return CeluAutograd.apply(A, alpha, False)
    return celu_forward_kernel(A, alpha)


def celu_(A, alpha=1.0):
    logger.debug("GEMS_KUNLUNXIN CELU_")
    check_inplace(A)
    if torch.is_grad_enabled() and A.requires_grad:
        return CeluAutograd.apply(A, alpha, True)
    result = celu_forward_kernel(A, alpha, out0=A)
    increment_version(A)
    return result
