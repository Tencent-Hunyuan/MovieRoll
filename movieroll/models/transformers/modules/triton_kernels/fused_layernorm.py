# Licensed under the TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/LICENSE
#
# Unless and only to the extent required by applicable law, the Tencent Hunyuan works and any
# output and results therefrom are provided "AS IS" without any express or implied warranties of
# any kind including any warranties of title, merchantability, noninfringement, course of dealing,
# usage of trade, or fitness for a particular purpose. You are solely responsible for determining the
# appropriateness of using, reproducing, modifying, performing, displaying or distributing any of
# the Tencent Hunyuan works or outputs and assume any and all risks associated with your or a
# third party's use or distribution of any of the Tencent Hunyuan works or outputs and your exercise
# of rights and permissions under this agreement.
# See the License for the specific language governing permissions and limitations under the License.

"""Four-warp Welford reduction for autocast BF16 LayerNorm + AdaLN, width 2048."""

import ctypes
import logging
from functools import lru_cache

import torch

from movieroll.commons.kernels import kernel_device, optional_kernel_errors

# Match PyTorch vectorized_layer_norm_kernel<float>. Each thread
# takes four groups of four values, then merges lanes before merging warps.
# Round (1 + gain) to BF16, and do not contract the last multiply and add.
_SOURCE = r"""
__device__ float get(unsigned short x) { return __uint_as_float((unsigned)x << 16); }
__device__ unsigned short bf(float x) {
  unsigned short b;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(x));
  return b;
}
struct Welford {
  float m, s;
  __device__ void merge(float mean, float var, float w) {
    float d = m - mean;
    m = .5f * (m + mean);
    s = (s + var) + (d * d) * w;
  }
};
extern "C" __global__ void exactLN(const unsigned short* x, const unsigned short* shift,
                                   const unsigned short* gain, void* out, float* scales,
                                   int size, int stride) {
  int t = threadIdx.x, r = blockIdx.x, lane = t % 32, warp = t / 32;
  int offset = r * 2048 + t * 4;
  Welford acc = {0.f, 0.f};
  float values[16];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    ushort4 q = *(const ushort4*)(x + offset + i * 512);
    unsigned short dat[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float v = values[i * 4 + j] = get(dat[j]);
      float d = v - acc.m;
      acc.m += d * (1.f / (i * 4 + j + 1));
      acc.s += d * (v - acc.m);
    }
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) {
    float m = __shfl_down_sync(0xffffffff, acc.m, i);
    float s = __shfl_down_sync(0xffffffff, acc.s, i);
    acc.merge(m, s, 128.f / i);
  }
  __shared__ Welford wr[4];
  if (!lane) wr[warp] = acc;
  __syncthreads();
  if (!t) {
    Welford left = wr[0], right = wr[1];
    left.merge(wr[2].m, wr[2].s, 256);
    right.merge(wr[3].m, wr[3].s, 256);
    left.merge(right.m, right.s, 512);
    wr[0] = {left.m, rsqrtf(left.s * (1.f / 2048) + 1.e-6f)};
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; i++) {
    ushort4 res;
    int base = (r / size) * stride + t * 4 + i * 512;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float z = (values[4 * i + j] - wr[0].m) * wr[0].s;
      float scale = get(bf(1.f + get(gain[base + j])));
      unsigned short y = bf(__fmul_rn(z, scale) + get(shift[base + j]));
      if (scales) values[4 * i + j] = get(y);
      else ((unsigned short*)&res)[j] = y;
    }
    if (!scales) *(ushort4*)((unsigned short*)out + offset + i * 512) = res;
  }
  if (!scales) return;

  // Reduce the BF16-rounded values, retaining all 16 elements per thread.
  float mx = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) mx = fmaxf(mx, fabsf(values[i]));
  for (int i = 16; i; i >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, i));
  __shared__ float maxima[4];
  if (!lane) maxima[warp] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
  float scale = fmaxf(__fdiv_rn(mx, 127.f), 1.e-12f);
  if (!t) scales[r] = scale;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    char4 q;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int code = __float2int_rn(__fdiv_rn(values[4 * i + j], scale));
      ((signed char*)&q)[j] = (signed char)max(-127, min(127, code));
    }
    *(char4*)((signed char*)out + offset + i * 512) = q;
  }
}
"""


def _check(result):
    code, *values = result
    if code:
        raise RuntimeError(str(code))
    return values[0] if values else None


@lru_cache(None)
def compile_layer_norm(device):
    """NVRTC needs no CUDA toolkit headers for this kernel. Cache per CUDA device."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return None
    try:
        try:
            from cuda.bindings import driver, nvrtc
        except ImportError:
            from cuda import cuda as driver, nvrtc  # cuda-python before the bindings split

        program = _check(nvrtc.nvrtcCreateProgram(_SOURCE.encode(), b"layer_norm.cu", 0, [], []))
        try:
            arch = f"--gpu-architecture=sm_{major}{minor}".encode()
            _check(nvrtc.nvrtcCompileProgram(program, 1, [arch]))
            binary = bytearray(_check(nvrtc.nvrtcGetCUBINSize(program)))
            _check(nvrtc.nvrtcGetCUBIN(program, binary))
        finally:
            nvrtc.nvrtcDestroyProgram(program)
        with torch.cuda.device(device):
            torch.cuda.current_stream(device)
            module = _check(driver.cuModuleLoadData(bytes(binary)))
            kernel = _check(driver.cuModuleGetFunction(module, b"exactLN"))
    except torch.OutOfMemoryError:
        raise
    except ImportError as error:
        logging.getLogger(__name__).debug(f"Using native LayerNorm because CUDA Python bindings are unavailable: {error}")
        return None
    except (*optional_kernel_errors(), AttributeError, TypeError) as error:
        logging.getLogger(__name__).warning(f"Using native LayerNorm because NVRTC is unavailable: {error}")
        return None

    def launch(x, shift, scale, out, tokens, scales=None, _module=module):
        args = (x.data_ptr(), shift.data_ptr(), scale.data_ptr(), out.data_ptr(),
                scales.data_ptr() if scales is not None else 0, tokens, scale.stride(1))
        types = (ctypes.c_void_p,) * 5 + (ctypes.c_int,) * 2
        if x.device != device:
            raise ValueError("LayerNorm kernel was compiled for a different device")
        with kernel_device(x, shift, scale, out, scales):
            stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
            _check(driver.cuLaunchKernel(kernel, x.size(1), 1, 1, 128, 1, 1, 0, stream, (args, types), 0))

    return launch
