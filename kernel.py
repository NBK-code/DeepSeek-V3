from typing import Tuple, Optional

import torch
import triton
import triton.language as tl
from triton import Config

@triton.jit
def act_quant_kernel(x_ptr, y_ptr, s_ptr, 
                     BLOCK_SIZE: tl.constexpr, scale_fmt: tl.constexpr):
    
    """
    Quantizes the input tensor 'x_ptr' and stores the result in 'y_ptr'
    and the scaling factor in 's_ptr' 
     
    Args:
        x_ptr: Pointer to the input tensor.
        y_ptr: Pointer to the output tensor where the quantized values will be stored.
        s_ptr: Pointer to the output tensor where scaling factors will be stored.

    Returns:
        None
    """
    
    pid = tl.program_id(axis = 0)                                                   # Block index along 0th dimension
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)                              # Indices within the block
    x = tl.load(x_ptr + offs).to(tl.float32)                                        # Load a BLOCK_SIZE chunk from global memory
    amax = tl.max(tl.abs(x))                                                        # Maximum within the block                    
    amax = tl.maximum(amax, 1e-4)                                                   # Clamp to 1e-4
    s = amax / 448.0                                                                # FP8 (E4M3) range is +/- 448
    if scale_fmt == "ue8m0":                                                        # Forces scale to be power of 2
        exp = tl.math.ceil(tl.math.log2(s))                                         # Power-of-two scales mean quantization is just bit-shifts
        s = tl.math.exp2(exp)                                                       # Power-of-two scaling is faster
    y = x / s                                                                       # Division by s allows for values to fit within FP8 range
    y = y.to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + offs, y)                                                       # Write the quantized vector back to global memory
    tl.store(s_ptr + pid, s)                                                        # Stores one scale per block

def act_quant(x: torch.Tensor, 
              block_size: int = 128,
              scale_fmt: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    
    """Quantizes the input tensor 'x' using blockwise quantization"""

    assert x.is_contiguous(), "Input tensor must be contiguous"
    assert x.size(-1) % block_size == 0, f"Last dimension must be divisible by block size"
    y = torch.empty_like(x, dtype = torch.float8_e4m3fn)
    s = x.new_empty(*x.size()[:-1], x.size(-1) // block_size, dtype = torch.float32)
    grid = lambda meta: (triton.cdiv(x.numel(), meta['BLOCK_SIZE']), )              # Grid tells Triton how many blocks to launch
    act_quant_kernel[grid](x, y, s, BLOCK_SIZE = block_size, scale_fmt = scale_fmt)
    return y, s
    

@triton.jit
def weight_dequant_kernel(x_ptr, s_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr):

    """
    Dequantizes weights using the scaling factors.

    Args:
        x_ptr: Pointer to quantized weights
        s_ptr: Pointer to the scaling factors
        y_pyr: Pointer to the output for dequantized weights
        M: Number of rows of the weight matrix
        N: Number of columns of the weight matrix
        BLOCK_SIZE: size of the block or tiling
    
    Returns:
        None
    """

    pid_m = tl.program_id(axis = 0)                                                 # Block index along row tiles
    pid_n = tl.program_id(axis = 1)                                                 # Block index along column tiles
    n = tl.cdiv(N, BLOCK_SIZE)                                                      # For indexing the scale matrix
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)                          # Shape: (BLOCK_SIZE,)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)                          # Shape: (BLOCK_SIZE,)
    offs = offs_m[:, None] * N + offs_n[None, :]                                    # Index all the elements within tile specified by pid_m and pid_n
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)                            # To deal with situation when the matrix size is not a multiple of the BLOCK_SIZE
    x = tl.load(x_ptr + offs, mask = mask).to(tl.float32)                           # Load quantized weights in float32 for accuracy
    s = tl.load(s_ptr + pid_m * n + pid_n)                                          # Shape of scale matrix = (M//Block_size, N//Block_size); s is a singular scale value
    y = x * s                                                                       # Multiply the tile by the scaling factor to dequantize
    tl.store(y_ptr + offs, y, mask = mask)                                          # Store to global memory


def weight_dequant(x: torch.Tensor, s: torch.Tensor, block_size: int = 128) -> torch.Tensor:

    """
    Dequantizes the given weight tensor using the provided scale tensor
    
    Args:
        x: The quantized weight tensor of shape (M, N).
        s: The scale tensor of shape (M // block_size, N // block_size)
    Returns:
        The dequantized weight tensor of the same shape as 'x'.
    """

    assert x.is_contiguous() and s.is_contiguous(), "Input tensors must be contiguous"
    assert x.dim() == 2 and s.dim() == 2, "Input tensors must have 2 dimensions"
    M, N = x.size()
    y = torch.empty_like(x, dtype = torch.get_default_dtype())
    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_SIZE']), triton.cdiv(N, meta['BLOCK_SIZE']))
    weight_dequant_kernel[grid](x, s, y, M, N, BLOCK_SIZE = block_size)
    return y

fp8_gemm_configs = [
    Config({'BLOCK_SIZE_M': block_m, 'BLOCK_SIZE_N': block_n, 'BLOCK_SIZE_K': 128}, num_stages=num_stages, num_warps=8)
    for block_m in [16, 32, 64] for block_n in [32, 64, 128] for num_stages in [3, 4, 5, 6]
]

@triton.autotune(configs=fp8_gemm_configs, key=['N', 'K'])
@triton.jit
def fp8_gemm_kernel(a_ptr, b_ptr, c_ptr, a_s_ptr, b_s_ptr,
                    M, N: tl.constexpr, K: tl.constexpr,
                    BLOCK_SIZE_M: tl.constexpr,
                    BLOCK_SIZE_N: tl.constexpr,
                    BLOCK_SIZE_K: tl.constexpr):
    
    """
    Performs matrix multiplications on FP8 matrices.
    The multiplication and accumulation occur in float 32.

    Args:
        a_ptr: Pointer to the first input matrix A.
        b_ptr: Pointer to the second input matrix B.
        c_ptr: Pointer to the output matrix C.
        a_s_ptr: Pointer to the scaling factor for matrix A.
        b_s_ptr: Pointer to the scaling factor for matrix B.
        M (int): Number of rows in matrix A and C.
        N (tl.constexpr): Number of columns in matrix B and C.
        K (tl.constexpr): Number of columns in matrix A and rows in matrix B.
        BLOCK_SIZE_M: Block size for the M dimension.
        BLOCK_SIZE_N: Block size for the N dimension.
        BLOCK_SIZE_K: Block size for the K dimension.

    Returns:
        None
    """

    pid_m = tl.program_id(axis = 0)                                                 # Tile row index
    pid_n = tl.program_id(axis = 1)                                                 # Tile column index
    k = tl.cdiv(K, BLOCK_SIZE_K)                                                    # No of iterations needed to cover the inner dimension K blockwise
    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M                # % M to make sure that all the pointers remain in-bounds
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N                # Masking later ensures that only the valid results are written
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]                          # Pointers to all elements of a tile in A matrix
    b_ptrs = b_ptr + offs_n[None, :] * K + offs_k[:, None]                          # Pointers to all elements of a tile in B matrix.
                                                                                    # "None" position in b_ptrs allows for B matrix tiles to be loaded transposed.
    a_s_ptrs = a_s_ptr + offs_m * k                                                 # Each row in a A tile has a scaling factor
    b_s_ptrs = b_s_ptr + (offs_n // BLOCK_SIZE_K) * k                               # This is quite confusing actually!!

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype = tl.float32)        # Accumulator for each C tile

    for i in range(k):
        a = tl.load(a_ptrs,                                                         # Load A tile
                    mask = offs_k[None, :] < K - i * BLOCK_SIZE_K, 
                    other = 0.0)
        b = tl.load(b_ptrs,                                                         # Load B tile
                    mask = offs_k[:, None] < K - i * BLOCK_SIZE_K, 
                    other = 0.0)
        a_s = tl.load(a_s_ptrs)
        b_s = tl.load(b_s_ptrs)
        accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K
        a_s_ptrs += 1
        b_s_ptrs += 1
    
    c = accumulator.to(c_ptr.dtype.element_ty)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask = mask)                                                # Store the output matrix


def fp8_gemm(a: torch.Tensor, a_s: torch.Tensor, b: torch.Tensor, b_s: torch.Tensor):

    """
    Performs matrix multiplication using FP8 precision.

    Args:
        a: The first input matrix
        a_s: The scaling factoor for the first input matrix
        b: The second input matrix
        b_s: The scaling factor for the second input matrix

    Returns:
        The result fo the matrix multiplication
    """

    assert a.is_contiguous() and b.is_contiguous(), "Input tensors must be contiguous"
    assert a_s.is_contiguous() and b_s.is_contiguous(), "Scaling factors must be contiguous"
    K = a.size(-1)                                                                  # Shape of a: (M, K)
    M = a.numel() // K                                                              # No of rows = no of elements / no of columns
    N = b.size(0)                                                                   # Shape of b: (N, K) (Not (K, N)). Faster to access row-major, transposed layout
    c = a.new_empty(*a.size()[:-1], N, dtype = torch.get_default_dtype())           # (*a_{batch}, M, N)
    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_SIZE_M']), triton.cdiv(N, meta['BLOCK_SIZE_N']))
    fp8_gemm_kernel[grid](a, b, c, a_s, b_s, M, N, K)
    return c