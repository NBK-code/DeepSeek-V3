import math
from dataclasses import dataclass
from typing import Tuple, Optional, Literal

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist                                                    # For distributed training and model parallelism
                                                                                    # Models' weights are split across GPUs

from kernel import act_quant, weight_dequant, fp8_gemm                              # Triton kernels

world_size = 1                                                                      # Number of separate processes that run the model in parallel
rank = 0                                                                            # (0,..., world_size - 1) identifies the process
block_size = 128
gemm_impl: Literal["bf16", "fp8"] = "bf16"
attn_impl: Literal["naive", "absorb"] = "absorb"                                    # Attention implementation

@dataclass
class ModelArgs:
    """
        Model arguments and hyperparametrs
    """
    max_batch_size: int = 8
    max_seq_len: int = 4096 * 4
    dtype: Literal["bf16", "fp8"] = "bf16"
    scale_fmt: Optional[str] = None
    vocab_size: int = 102400
    dim: int = 2048
    inter_dim: int = 10944
    moe_inter_dim: int = 1408
    n_layers: int = 27
    n_dense_layers: int = 1
    n_heads: int = 16

    #moe
    n_routed_experts: int = 64
    n_shared_experts: int = 2
    n_activated_experts: int = 6
    n_expert_groups: int = 1
    n_limited_groups: int = 1
    score_func: Literal["softmax", "sigmoid"] = "softmax"
    route_scale: float = 1.0

    #mla
    q_lora_rank: int = 0
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128

    #yarn
    original_seq_len: int = 4096
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    mscale: float = 1.0

class ParallelEmbedding(nn.Module):

    """Embedding layer with paralleism support"""                                   # Row sharded embedding design

    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        assert vocab_size % world_size == 0, f"Vocab size must be divisible by world size"

        self.part_vocab_size = vocab_size // world_size                             # Partial vocab size
        self.vocab_start_idx = rank * self.part_vocab_size                          # Vocab start index for a process depends on the rank
        self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size

        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:                             # x: (batch, seq_len)
                                                                                    # Whole sequence is sent to all the ranks
        if world_size > 1:
            mask = (x < self.vocab_start_idx) | (x >= self.vocab_end_idx)           # Mask = False when the token falls within partial vocab
            x = x - self.vocab_start_idx                                            # Get local token index
            x[mask] = 0                                                             # Retain only local token indices that are within partial vocab of a rank
        
        y = F.embedding(x, self.weight)                                             # y: (batch, seq_len, dim)

        if world_size > 1:
            y[mask] = 0                                                             # Zero out embeddings corresponding to x = 0
            dist.all_reduce(y)                                                      # Collect all and sum

        return y

def linear(x: torch.Tensor, 
           weight: torch.Tensor, 
           bias: Optional[torch.Tensor] = None, 
           scale_fmt: Optional[str] = None) -> torch.Tensor:

    if weight.element_size() > 1:                                                   # element_size() gives no. of bytes
        return F.linear(x, weight, bias)                                            # element_size() > 1 => Weights not quantized
                                                                                    # F.linear() provides more control over nn.Linear()
    elif gemm_impl == "bf16":                                                       # Weights are quantized and we want bf16 gemm
        weight = weight_dequant(weight, weight.scale)                               # We lannd here when the weight is quantized, but want the output in higher precision
        return F.linear(x, weight, bias)                                            # F.linear() provides more control over nn.Linear()
    
    else:                                                                           # We land here when weight is quantized and want the output in quantized format
        x, scale = act_quant(x, block_size, scale_fmt)                              # Activation quantization, returns quantized x and the scale
        y = fp8_gemm(x, scale, weight, weight.scale)                                # FP8 matrix multiplication. Pass x and x_scale, weight and weight_scale
        if bias is not None:
            y += bias
        return y

class Linear(nn.Module):

    dtype = torch.bfloat16                                                          # Class default datatype if dtype is not passed 
    scale_fmt: Optional[str] = None

    def __init__(self, in_features: int, 
                 out_features: int, 
                 bias: bool = False, dtype = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features,                        # Initialization os done else where
                                               in_features, 
                                               dtype = dtype or Linear.dtype))      # If dtype is not given, choose default dtype

        if self.weight.element_size() == 1:                                         # If quantization
            scale_out_features = (out_features + block_size -1) // block_size       # ceil(out_features / block_size)
            scale_in_features = (in_features + block_size - 1) // block_size        # ceil(in_features / block_size)
            self.scale = nn.Parameter(torch.empty(scale_out_features,               # Weight scaling is initialized as empty
                                                  scale_in_features,                # Scale is set to Parameter i.e. scale is intended to be learnable
                                                  dtype = torch.float32))           # Note that scale is in float32 format
            self.weight.scale = self.scale                                          # weight.scale is needed for triton kernel 
        else:
            self.register_parameter("scale", None)                                  # Register scale as None if no quantization

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))                     # Initialization is done else where
        else:
            self.register_parameter("bias", None)                                   # Register bias as None if no bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias, self.scale_fmt)                    # scale_fmt required for activation quantization is passes here


class ColumnParallelLinear(Linear):                                                 # Inherited from Linear class
                                                                                    # Output features are split across GPUs
                                                                                    # Use this when output dimension is large
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        
        assert out_features % world_size == 0
        self.part_out_features = out_features // world_size                         # Each GPU stores (out_features / world_size, in_features) size of weight matrix

        super().__init__(in_features, self.part_out_features, bias, dtype)          # Call super with sharded dimensions

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = linear(x, self.weight, self.bias)                                       # No all_reduce
        return y                                                                    # Outputs must be concatenated
                                                                                    # The code that uses this layer decides when to gather outputs
    
class RowParallelLinear(Linear):                                                    # Inherited from Linear class
                                                                                    # Input features are split across GPUs
                                                                                    # Use this when input dimension is large
    def __init__(self, in_features: int, out_features: int, bias = False, dtype = None):

        assert in_features % world_size == 0
        self.part_in_features = in_features // world_size                           # Each GPU stores (out_features, in_feature / world_size) size of weight matrix

        super().__init__(self.part_in_features, out_features, bias, dtype)          # Call super with sharded dimensions

    def forward(self, x: torch.Tensor) -> torch.Tensor:                             # Each GPU computes a partial output because it has only part of the weight matrix

        y = linear(x, self.weight)
        if world_size > 1:
            dist.all_reduce(y)                                                      # Partial outputs are summed across all GPUs
        if self.bias is not None:                                                   # Every GPU needs the full output to feed into the next layer
            y += self.bias                                                          # all_reduce() must happen immediately, otherwise next layers break
        return y

class RMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor):
        return F.rms_norm(x, (self.dim,), self.weight, self.eps)

def precompute_freqs_cis(args: ModelArgs) -> torch.Tensor:

    dim = args.qk_rope_head_dim                                                     # Has to be a even number
    seqlen = args.max_seq_len                                                       # Training is done with a context length of max_seq_len
    beta_fast = args.beta_fast                                                      
    beta_slow = args.beta_slow
    base = args.rope_theta                                        
    factor = args.rope_factor

    def find_correction_dim(num_rotations, dim, base, max_seq_len):                 # i(R) = d/2 * ln(L/2*pi*R) / ln(theta)
                                                                                    # i(R) = [0, 1, 2, ..., d/2 - 1]
        return dim * math.log(max_seq_len / (2 * math.pi * num_rotations)) / (2 * math.log(base))


    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))      # i_low = floor( i(beta_fast) )
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))     # i_high = ceil( i(beta_slow) )

        return max(low, 0), min(high, dim - 1)                                      # This maybe a harmless bug. It should be min(high, dim//2 - 1)
    

    def linear_ramp_factor(min, max, dim):                                          
        if min == max:
            max += 0.001
        linear_func = (torch.arange(dim, dtype = torch.float32) - min)/(max - min)  # linear_func = (i - i_min) / (i_max - i_min)
        ramp_func = torch.clamp(linear_func, 0, 1)                                  # Here torch.arange = [0, 1, 2, ..., d/2 - 1] shape: (d / 2)
        return ramp_func
    
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype = torch.float32) / dim))  # torch.arange = [0, 2, 4, ..., d - 2]
                                                                                    # Shape: (d / 2)
    if seqlen > args.original_seq_len:                                              # If the inference context length exceeds training context length 
        low, high = find_correction_range(beta_fast,                                # i_low, i_high
                                          beta_slow, 
                                          dim, base, 
                                          args.original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)                        # smooth = 1 - (i - i_min) / (i_max - i_min) for i_min <= i <= i_max. Shape: (d / 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth                      # Shape: (d / 2) 

    t = torch.arange(seqlen)                                                        # Shape: (seqlen)
    freqs = torch.outer(t, freqs)                                                   # Shape: (seqlen, d / 2)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)                          # torch.polar(magnitude, angle)
    return freqs_cis                                                                # Shape: (seqlen, d / 2)

def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:

    dtype = x.dtype                                                                 # Shape: (batch, seq_len, n_heads, head_dim)
    x = torch.view_as_complex(x.float().view(*x.shape[:-1], -1, 2))                 # Shape: (batch, seq_len, n_heads, head_dim / 2)
    freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))                         # Shape: (1, seq_len, 1, head_dim / 2)
    y = torch.view_as_real(x * freqs_cis).flatten(3)                                # Shape: (batch, seq_len, n_heads, head_dim)
    return y.to(dtype)


class MLA(nn.Module):

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.n_local_heads = args.n_heads // world_size                              # World size is no of GPUs
        self.q_lora_rank = args.q_lora_rank
        self.kv_lora_rank = args.kv_lora_rank
        self.qk_nope_head_dim = args.qk_nope_head_dim
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.qk_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim
        self.v_head_dim = args.v_head_dim

        if self.q_lora_rank == 0:
            self.wq = ColumnParallelLinear(self.dim, self.n_heads * self.qk_head_dim)
        else:
            self.wq_a = Linear(self.dim, self.q_lora_rank)
            self.q_norm = RMSNorm(self.q_lora_rank)
            self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.qk_head_dim)

        self.wkv_a = Linear(self.dim, self.kv_lora_rank + self.qk_rope_head_dim)
        self.kv_norm = RMSNorm(self.kv_lora_rank)
        self.wkv_b = ColumnParallelLinear(self.kv_lora_rank, self.n_heads * (self.qk_nope_head_dim + self.v_head_dim))
        self.wo = RowParallelLinear(self.n_heads * self.v_head_dim, self.dim)
        self.softmax_scale = self.qk_head_dim ** -0.5

        if args.max_seq_len > args.original_seq_len:
            mscale = 0.1 * args.mscale * math.log(args.rope_factor) + 1.0
            self.softmax_scale = self.softmax_scale * mscale * mscale

        if attn_impl == "naive":
            self.register_buffer("k_cache", 
                                 torch.zeros(args.max_batch_size, 
                                             args.max_seq_len, 
                                             self.n_local_heads, 
                                             self.qk_head_dim), 
                                persistent = False)
            self.register_buffer("v_cache", 
                                 torch.zeros(args.max_batch_size, 
                                             args.max_seq_len, 
                                             self.n_local_heads, 
                                             self.v_head_dim), 
                                persistent = False)

        else:
            self.register_buffer("kv_cache", 
                                 torch.zeros(args.max_batch_size,
                                             args.max_seq_len,
                                             self.kv_lora_rank),
                                persistent = False)
            self.register_buffer("pe_cache", 
                                 torch.zeros(args.max_batch_size,
                                             args.max_seq_len,
                                             self.qk_rope_head_dim),
                                persistent = False)

    
    def forward(self, x: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor]):

        bsz, seqlen, _ = x.size()                                                   # (batch, 1, dim)
        end_pos = start_pos + seqlen

        # Query
        if self.q_lora_rank == 0:
            q = self.wq(x)                                                          # No going to latent space for the query
        else:
            q = self.wq_b(self.q_norm(self.wq_a(x)))                                # (batch, 1, n_heads * qk_head_dim)
        q = q.view(bsz, seqlen, self.n_local_heads, self.qk_head_dim)                     # (batch, 1, n_heads, qk_head_dim)
        q_nope, q_pe = torch.split(q,                                               # (batch, 1, n_heads, qk_nope_head_dim), (batch, 1, n_heads, qk_rope-head_dim)
                                   [self.qk_nope_head_dim, self.qk_rope_head_dim], 
                                   dim = -1)
        q_pe = apply_rotary_emb(q_pe, freqs_cis)                                    # (batch, 1, n_heads, qk_rope_head_dim)

        # Key - Value
        kv = self.wkv_a(x)                                                          # (batch, 1, kv_lora_rank + qk_rope_head_dim)
        kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim],      # (batch, 1, kv_lora_rank), (batch, 1, qk_rope_head_dim)
                               dim = -1)
        k_pe = apply_rotary_emb((k_pe.unsqueeze(2)), freqs_cis)                     # (batch, 1, 1, qk_rope_head_dim)

        if attn_impl == "naive":
            # Query
            q = torch.cat([q_nope, q_pe], dim = -1)                                 # (batch, 1, n_heads, qk_nope_head_dim + qk_rope_head_dim)

            # Key - Value
            kv = self.wkv_b(self.kv_norm(kv))                                       # (batch, 1, n_heads * (qk_nope_head_dim + v_head_dim))
            kv = kv.view(bsz, seqlen, self.n_local_heads,                           # (batch, 1, n_heads, qk_nope_head_dim + v_head_dim)
                         self.qk_nope_head_dim + self.v_head_dim)
            k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim = -1)
            k = torch.cat([k_nope, k_pe.expand(-1, -1, self.n_local_heads, -1)], dim = -1)
            self.k_cache[:bsz, start_pos: end_pos] = k                              # (batch, full_seq_len, n_heads, d_qk); d_qk = qk_nope_head_dim + qk_rope_head_dim
            self.v_cache[:bsz, start_pos: end_pos] = v                              # (batch, full_seq_len, n_heads, v_head_dim)
            scores = torch.einsum("bshd, bthd->bsht",                               # Einsum notations: b = batch, s = 1, t = full_seq_len, h = heads, 
                                  q,                                                # Einsum notations: c = kv_lora_rank, d = dim (k, v, q), r = qk_rope_head_dim
                                  self.k_cache[:bsz, :end_pos]) * self.softmax_scale

        else:
            # "Absorb" implementation. Do not explicitly compute k and v vectors
            wkv_b = self.wkv_b.weight if self.wkv_b.scale is None else weight_dequant(self.wkv_b.weight, self.wkv_b.scale, block_size)
            wkv_b = wkv_b.view(self.n_local_heads, -1, self.kv_lora_rank)           # (kv_lora_rank, n_heads * (qk_nope_head_dim + v_head_dim)) -> (n_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank)
            # q_nope = q_nope * W_{UK}^T
            q_nope = torch.einsum("bshd,hdc->bshc",                                 # (batch, 1, n_heads, kv_lora_rank)
                                  q_nope,                                           # (batch, 1, n_heads, qk_nope_head_dim)
                                  wkv_b[:,:self.qk_nope_head_dim])                  # (n_heads, qk_nope_head_dim, kv_lora_rank)
            self.kv_cache[:bsz, start_pos: end_pos] = self.kv_norm(kv)              # (batch, full_seq_len, kv_lora_rank)
            self.pe_cache[:bsz, start_pos: end_pos] = k_pe.squeeze(2)               # (batch, full_seq_len, qk_rope_head_dim)

            # Notice that kv_cache and pe_cache does not depend on n_heads. That is we have one cache for all the heads.

            scores = (torch.einsum("bshc,btc->bsht",                                # (batch, 1, n_heads, full_seq_len)
                                   q_nope,                                          # (batch, 1, n_heads, kv_lora_rank)
                                   self.kv_cache[:bsz, :end_pos]) +                 # (batch, full_seq_len, kv_lora_rank)
                      torch.einsum("bshr,btr->bsht",                                # (batch, 1, n_heads, full_seq_len)
                                   q_pe,                                            # (batch, 1, n_heads, qk_rope_head_dim)
                                   self.pe_cache[:bsz, :end_pos])) * self.softmax_scale
        if mask is not None:
            scores += mask.unsqueeze(1)
        
        scores = scores.softmax(dim = -1, dtype = torch.float32).type_as(x)

        if attn_impl == "naive":
            x = torch.einsum("bsht,bthd->bshd",                                     # (batch, 1, n_heads, v_head_dim)
                             scores, self.v_cache[:bsz, :end_pos])
        else:
            x = torch.einsum("bsht,btc->bshc",                                      # (bath, 1, n_heads, kv_lora_rank)
                             scores, self.kv_cache[:bsz, :end_pos])
            x = torch.einsum("bshc,hdc->bshd",                                      # (bath, 1, n_heads, v_head_dim)
                             x, wkv_b[:, -self.v_head_dim:])
        x = self.wo(x.flatten(2))
        return x
        

class MLP(nn.Module):

    def __init__(self, dim: int, inter_dim: int):
        super().__init__()
        self.w1 = ColumnParallelLinear(dim, inter_dim)
        self.w2 = RowParallelLinear(inter_dim, dim)
        self.w3 = ColumnParallelLinear(dim, inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class Gate(nn.Module):

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.dim = args.dim
        self.topk = args.n_activated_experts
        self.n_groups = args.n_expert_groups
        self.topk_groups = args.n_limited_groups
        self.score_func = args.score_func
        self.route_scale = args.route_scale

        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        self.bias = nn.Parameter(torch.empty(args.n_routed_experts, dtype = torch.float32)) if self.dim == 7168 else None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                                                                                    # x: (N, dim)  MoE forward does x = x.xiew(-1, d)
        scores = linear(x, self.weight)                                             # (N, n_routed_experts)
        
        if self.score_func == "softmax":
            scores = scores.softmax(dim = -1, dtype = torch.float32)
        else:
            scores = scores.sigmoid()
        original_scores = scores                                                    # Scores before bias and group masking that follows next
        
        if self.bias is not None:
            scores = scores + self.bias
        
        if self.n_groups > 1:
            scores = scores.view(x.size(0), self.n_groups, -1)                      # (N, n_groups, n_routed_experts / n_groups)
            if self.bias is None:
                # Find maximum within each group and use that score as representative score for that group
                group_scores = scores.amax(dim = -1)                                # (N, n_groups)  
            else:
                # Take top 2 expert score values inside each group and sum those top 2 values
                group_scores = scores.topk(2, dim = -1)[0].sum(dim = -1)            # (N, n_groups)
            indices = group_scores.topk(self.topk_groups, dim = -1)[1]              # (N, topk_groups); returns indices
                                                                                    # new_ones creates a tensor on the same device as scores
            mask = scores.new_ones(x.size(0),                                       # First construct a mask filled with True of shape (N, n_groups)
                                   self.n_groups,                                   # Fill the mask with False at positions given by indices
                                   dtype = bool).scatter_(1, indices, False)        # True -> masked, False -> allowed
            
            # Mask out entire disallowed groups
            scores = scores.masked_fill_(mask.unsqueeze(-1),                        # Add expert dimension to mask -> (N, n_groups, 1) 
                                         float("-inf")).flatten(1)                  # Broadcast to shape of scores (N, n_groups, n_routed_experts / n_groups)
                                                                                    # Flatten to (N, n_routed_experts)
        
        indices = torch.topk(scores, self.topk, dim = -1)[1]                        # For each token, we select the topk expert IDs with the highest masked scores; (N, topk)
        weights = original_scores.gather(1, indices)                                # (N, topk)
        if self.score_func == "sigmoid":
            weights /= weights.sum(dim = -1, keepdim = True)                        # Normalize to 1
        weights *= self.route_scale                                                 # Global sclaing factor
        return weights.type_as(x), indices                                          # (N, topk), (N, topk)

class Expert(nn.Module):

    def __init__(self, dim: int, inter_dim: int):
        super().__init__()
        self.w1 = Linear(dim, inter_dim)
        self.w2 = Linear(inter_dim, dim)
        self.w3 = Linear(dim, inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class MoE(nn.Module):

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.dim = args.dim
        assert args.n_routed_experts % world_size == 0, f"Number of experts must be divisible by world size"
        self.n_routed_experts = args.n_routed_experts
        self.n_local_experts = args.n_routed_experts // world_size
        self.n_activated_experts = args.n_activated_experts
        self.experts_start_idx = rank * self.n_local_experts
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
        self.gate = Gate(args)
        self.experts = nn.ModuleList([Expert(args.dim, args.moe_inter_dim) if self.experts_start_idx <= i < self.experts_end_idx else None
                                      for i in range(self.n_routed_experts)])
        self.shared_experts = MLP(args.dim, args.n_shared_experts * args.moe_inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        shape = x.size()                                                            # (batch, 1, dim)
        x = x.view(-1, self.dim)                                                    # (batch * 1, dim)
        weights, indices = self.gate(x)                                             # For each token, the gate specifies the weight and index of the expert
        y = torch.zeros_like(x)                                                      # (batch * 1, dim); output accumulator
        counts = torch.bincount(indices.flatten(),                                  # How many tokens route to each expert
                                minlength = self.n_routed_experts).tolist()
        for i in range(self.experts_start_idx, self.experts_end_idx):
            if counts[i] == 0:                                                      # If no token is routed to expert i, skip it
                continue
            expert = self.experts[i]
            idx, top = torch.where(indices == i)                                    # Find which tokens route to this expert
            y[idx] += expert(x[idx]) * weights[idx, top, None]
        z = self.shared_experts(x)
        if world_size > 1:
            dist.all_reduce(y)                                                      # Agrregate across all devices
        return (y + z).view(shape)

class Block(nn.Module):

    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.attn = MLA(args)
        self.ffn = MLP(args.dim, args.inter_dim) if layer_id < args.n_dense_layers else MoE(args)
        self.attn_norm = RMSNorm(args.dim)
        self.ffn_norm = RMSNorm(args.dim)

    def forward(self, x: torch.Tensor, 
                start_pos: int, 
                freqs_cis: torch.Tensor, 
                mask: Optional[torch.Tensor]) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), start_pos, freqs_cis, mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x

class Transformer(nn.Module):

    def __init__(self, args: ModelArgs):

        global world_size, rank
        world_size = dist.get_world_size() if dist.is_initialized() else 1          # Number of GPUs
        rank = dist.get_rank() if dist.is_initialized() else 0                      # Current GPU index

        Linear.dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
        Linear.scale_fmt = args.scale_fmt

        super().__init__()

        self.max_seq_len = args.max_seq_len
        self.embed = ParallelEmbedding(args.vocab_size, args.dim)
        self.layers = torch.nn.ModuleList()
        for layer_id in range(args.n_layers):
            self.layers.append(Block(layer_id, args))
        self.norm = RMSNorm(args.dim)
        self.head = ColumnParallelLinear(args.dim,                                  # Output projection head
                                         args.vocab_size, 
                                         dtype = torch.get_default_dtype())
        self.register_buffer("freqs_cis", precompute_freqs_cis(args), persistent = False)

    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor, start_pos = 0):

        seqlen = tokens.size(1)
        h = self.embed(tokens)                                                      # Embedding layer
        freqs_cis = self.freqs_cis[start_pos: start_pos + seqlen]
        mask = None
        if seqlen > 1:                                                              # seqlen > 1 during prefill phase
            mask = torch.full((seqlen, seqlen),                                     # Causal attention mask needed during prefill
                              float("-inf"),                                        # During autoregressive generation, we use the KV cache
                              device = tokens.device).triu_(1)                      # which is causal by design
        for layer in self.layers:                                                   # Transformer layers
            h = layer(h, start_pos, freqs_cis, mask)
        h = self.norm(h)[:, -1]                                                     # Select only the last token
        logits = self.head(h)                                                       # Output logits corresponding to the last token
        if world_size > 1:                                                          # Collect pieces of logits from all GPUs.
            all_logits = [torch.empty_like(logits) for _ in range(world_size)]
            dist.all_gather(all_logits, logits)
            logits = torch.cat(all_logits, dim = -1)
        return logits
        

if __name__ == "__main__":
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    args = ModelArgs()
    x = torch.randint(0, args.vocab_size, (2, 128))
    model = Transformer(args)
    print(model(x).size())