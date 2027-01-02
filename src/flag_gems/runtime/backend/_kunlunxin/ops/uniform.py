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
import struct
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)
from flag_gems.utils.shape_utils import volume

logger = logging.getLogger(__name__)


@lru_cache(maxsize=128)
def _exclusive_limit(dtype, upper):
    # Compute one scalar per interval. XPU cannot lower a BF16 scalar
    # bitcast in Triton. BF16 values occupy the top half of an FP32 word.
    if dtype == torch.float16:
        fmt, word, step = ">e", ">H", 1
    else:
        fmt, word = ">f", ">I"
        step = 65536 if dtype == torch.bfloat16 else 1
    bits = struct.unpack(word, struct.pack(fmt, upper))[0]
    bits -= bits % step
    # Keep a representable bound already below the Python scalar, e.g.
    # FP16(0.1). Otherwise take its predecessor, including for -0.0.
    bound = struct.unpack(fmt, struct.pack(word, bits))[0]
    if bound < upper:
        return bound
    if bound == 0:
        bits = (1 << (8 * struct.calcsize(word) - 1)) + step
    elif bound > 0:
        bits -= step
    else:
        bits += step
    return struct.unpack(fmt, struct.pack(word, bits))[0]


@triton.jit(do_not_specialize=["philox_seed", "philox_offset"])
def uniform_kernel(
    out_ptr,
    N,
    philox_seed,
    philox_offset,
    from_,
    to,
    limit,
    BLOCK: tl.constexpr,
    CARRY: tl.constexpr,
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Carry into the high counter when a launch straddles 2**32.
    low = c0 + i4.to(tl.uint32)
    if CARRY:
        c1 += (low < c0).to(tl.uint32)
    c0 = low
    _O = c0 * 0
    r0, r1, r2, r3 = tl.philox(philox_seed, c0, c1, _O, _O)
    r0 = uint_to_uniform_float(r0) * (to - from_) + from_
    r1 = uint_to_uniform_float(r1) * (to - from_) + from_
    r2 = uint_to_uniform_float(r2) * (to - from_) + from_
    r3 = uint_to_uniform_float(r3) * (to - from_) + from_
    r0 = tl.minimum(r0, limit)
    r1 = tl.minimum(r1, limit)
    r2 = tl.minimum(r2, limit)
    r3 = tl.minimum(r3, limit)
    off_0 = tl.program_id(0) * BLOCK * 4 + tl.arange(0, BLOCK)
    off_1 = off_0 + BLOCK
    off_2 = off_1 + BLOCK
    off_3 = off_2 + BLOCK
    tl.store(out_ptr + off_0, r0, mask=off_0 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_1, r1, mask=off_1 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_2, r2, mask=off_2 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_3, r3, mask=off_3 < N, eviction_policy="evict_first")


UNROLL = 4


def _launch_config(N):
    # Four draws per lane. Give small outputs several independent tiles
    # while keeping larger tiles for sustained Philox throughput.
    return (256 if N <= 16384 else 1024), 16


def uniform_(self, from_=0.0, to=1.0, *, generator=None):
    logger.debug("GEMS_KUNLUNXIN UNIFORM_")
    if from_ > to:
        raise RuntimeError("uniform_ expects a valid [from, to) interval")
    N = volume(self.shape)
    if not N:
        return self
    BLOCK, num_warps = _launch_config(N)
    grid = (triton.cdiv(N, BLOCK * UNROLL),)

    # The four output vectors are stored separately. Even a partial tile
    # can consume all BLOCK counters in its first vector.
    increment = grid[0] * BLOCK
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    out = self
    if not self.is_contiguous():
        out = torch.empty(self.shape, device=self.device, dtype=self.dtype)
    with torch_device_fn.device(self.device):
        uniform_kernel[grid](
            out,
            N,
            philox_seed,
            philox_offset,
            from_,
            to,
            max(float(from_), _exclusive_limit(self.dtype, float(to))),
            BLOCK=BLOCK,
            CARRY=(philox_offset & 0xFFFFFFFF) + increment > 2**32,
            num_warps=num_warps,
        )
    return self if out is self else self.copy_(out)
