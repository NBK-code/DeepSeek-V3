# DeepSeek V3 Transformer — Minimal Reproduction

This repository contains a clean, modular re-implementation of the **DeepSeek** architecture, including its key innovations:

- **ColumnParallelLinear / RowParallelLinear** for tensor parallelism  
- **Multi-Head Latent Attention (MLA)**  
- **DeepSeek-MoE routing**  
- **Context-length extension via linear ramp (YaRN-style RoPE)**  
- **FP8/bfloat16 GEMM using Triton kernels**

The goal is to provide a readable, hackable, research-friendly codebase with enough comments that captures the core mechanisms of DeepSeek models.

---

## Features

### 1. Parallel Linear Layers

DeepSeek uses **tensor parallelism** to split matrix multiplications across GPUs:

`ColumnParallelLinear`
- Splits **output features** across devices  
- Each rank holds a shard of the weight matrix  
- Outputs are concatenated later  
- Good when output dimension is large  

`RowParallelLinear`
- Splits **input features** across devices  
- Each rank computes partial outputs  
- Results are combined via an all-reduce  
- Good when input dimension is large  

Together, these two layers form the backbone of multi-GPU model parallelism.

---

### 2. Multi-Head Latent Attention (MLA)

MLA is a major innovation in DeepSeek:

- Keys and values are generated in a **low-dimensional latent space**  
- Query vectors are split into:
  - **NoPE part** (non-positional)
  - **PE part** (rotary positional embeddings)
- Two execution paths:
  - **Naive mode** – explicitly materialize K/V tensors
  - **Absorb mode** – reconstruct K/V implicitly using low-rank projections  
- Reduces KV cache memory usage and speeds up inference  
- Supports long context lengths efficiently  

This makes MLA a more scalable alternative to traditional multi-head attention.

---

### 3. DeepSeek-MoE (Mixture of Experts)

The MoE implementation includes:

- Learned gating network  
- Group-limited routing (only certain expert groups active)  
- Per-token top-k expert selection  
- A mix of **shared experts** and **routed experts**
- Efficient row/column parallelism inside experts  

MoE allows you to scale the model capacity without proportionally increasing compute.

---

### 4. Context-Length Extension via Linear Ramp (YaRN)

To support longer context than trained on, we modify RoPE frequencies using a **linear ramp**:

- Determine which rotary frequency bands are unstable at long positions  
- Smoothly interpolate between original RoPE and a scaled version  
- Prevents degeneration when context length is extended 4×–16×  
- Very cheap to compute and does not require retraining  

This implements the same idea as **YaRN** used in modern long-context LLMs.

---

### 5. FP8 + Triton Kernel Integration (Optional)

If weights are quantized:

- Activations are quantized using `act_quant`  
- Weights are dequantized or kept in FP8  
- Multiplication is done using the custom Triton kernel `fp8_gemm`  

All linear layers automatically select:

- native `bf16` GEMM, or  
- FP8 GEMM depending on weight dtype  

Useful for extremely memory-efficient inference.

---

## Model Architecture Overview

Each Transformer block consists of:

1. RMSNorm  
2. MLA attention  
3. Residual connection  
4. RMSNorm  
5. Feedforward network (`MLP` or `MoE`)  
6. Residual connection  

KV caches are maintained per rank for incremental decoding.

---

## Generation

`generate()` provides:

- Autoregressive decoding with KV cache  
- Temperature sampling (Gumbel-max trick)  
- EOS detection & early stopping  
- Multi-GPU compatible prompt broadcasting  
- Chat-style prompting via HuggingFace tokenizer  

---

## References

### **DeepSeek Papers & Technical Reports**

- **DeepSeek-V3 Technical Report** — describes the V3 architecture with Mixture-of-Experts and Multi-Head Latent Attention (MLA).  
  https://arxiv.org/html/2412.19437v1

- **DeepSeek-V3.2: Technical Advances** — extended architecture improvements including sparse attention and efficiency scaling.  
  https://arxiv.org/abs/2512.02556

- **Graphcore DeepSeek Research Portal** — curated links to DeepSeek V3/R1 technical reports and analyses.  
  https://graphcore-research.github.io/deepseek/

---

### **Model Parallelism**

- **Megatron-LM: Training Multi-Billion Parameter LMs Using Model Parallelism** — core reference for Column/Row Parallel Linear layers.  
  https://arxiv.org/abs/1909.08053

- **Megatron-LM GitHub**  
  https://github.com/NVIDIA/Megatron-LM

---

### **Mixture-of-Experts (MoE)**

- **Outrageously Large Neural Networks: The Sparsely-Gated MoE Layer**  
  https://arxiv.org/abs/1701.06538

- **Switch Transformer: Scaling to Trillion-Parameter Models**  
  https://arxiv.org/abs/2101.03961

---

### **Rotary Positional Embeddings & Long Context**

- **RoFormer: Enhanced Transformer with Rotary Position Embedding**  
  https://arxiv.org/abs/2104.09864

- **YaRN: Efficient Context Window Extension of Large Language Models**  
  https://arxiv.org/abs/2309.00071

---

### **Quantization & Efficient Kernels**

- **8-bit Optimizers via Block-Wise Quantization**  
  https://arxiv.org/abs/2110.02861

- **FP8 Formats for Deep Learning (NVIDIA)**  
  https://arxiv.org/abs/2209.05433

---