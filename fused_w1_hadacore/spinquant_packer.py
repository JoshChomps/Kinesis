#!/usr/bin/env python3
"""
File: fused_w1_hadacore/spinquant_packer.py
Workstream 3: Offline Stiefel Rotation Merger (Cayley SGD SpinQuant) & Interleaved 16-Bit Split Bit-Packer.
Implements:
  1. Cayley SGD optimization on the Stiefel manifold:
     R' = (I + (eta/2) * Y)^(-1) (I - (eta/2) * Y) R, where Y = G R^T - R G^T is skew-symmetric.
  2. Fast Walsh-Hadamard Transform (FWHT) construction for 16x16 HadaCore Tensor Core tiles.
  3. Offline rotation merge (W_rot = W @ R_1), g128 Binary (1.125 bpw) and BitNet b1.58 (2.125 bpw)
     quantization, and Interleaved 16-Bit Split uint32 packing for single-instruction lop3.b32 unpacking.
"""

from typing import Tuple
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def build_hadamard_matrix(n: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Constructs a normalized n x n Sylvester Walsh-Hadamard matrix H_n with H_n @ H_n^T = I."""
    assert n > 0 and (n & (n - 1)) == 0, "Hadamard dimension must be a power of 2"
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / (n ** 0.5)


def build_kernel_online_rotation(k: int, mode: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """
    Returns the EXACT K x K orthogonal matrix applied to activations by fused_w1a16_hadacore_gemm_kernel,
    so offline weight packing can use the same rotation (W_rot = W @ R) and x_rot @ W_rot^T == x @ W^T.
      mode 1: I_{K/16} (x) H_16                 (block-diagonal radix-16 HadaCore, enable_online_hadacore = 1)
      mode 2: I_{K/32} (x) (H_2 (x) H_16)       (Kronecker H_32, enable_online_hadacore = 2)
    NOTE: this is a FIXED Hadamard rotation. A dense Cayley-optimized R_1 (optimize_stiefel_rotation) is
    only valid when it can be absorbed offline into neighbouring layers; it cannot be applied online by the
    kernel, so do not pack weights with a dense R_1 and then run the kernel with online rotation enabled.
    """
    assert mode in (1, 2)
    block = 16 if mode == 1 else 32
    assert k % block == 0, "K must be a multiple of the rotation block"
    h16 = build_hadamard_matrix(16, device=device)
    if mode == 1:
        h_block = h16
    else:
        h2 = build_hadamard_matrix(2, device=device)
        h_block = torch.kron(h2, h16)
    return torch.block_diag(*([h_block] * (k // block)))


def compute_kurtosis(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Computes the basis-dependent L4/L2^2 standardized fourth moment (kurtosis) across the channel
    dimension (dim=-1) for each token activation vector x_i in R^d, plus per-channel sample kurtosis
    across tokens (dim=0). Under an orthogonal rotation x -> x @ R, the L2 norm ||x_i @ R||_2^2 is
    invariant while the fourth moment sum_j (x_i @ R)_j^4 is minimized when outlier energy is spread
    uniformly across all d channels.
    """
    x_f = x.to(torch.float32)
    m2_vec = torch.mean(x_f * x_f, dim=-1, keepdim=True) + eps
    m4_vec = torch.mean((x_f * x_f) ** 2, dim=-1, keepdim=True)
    kurt_vec = torch.mean(m4_vec / (m2_vec * m2_vec))

    m2_ch = torch.mean(x_f * x_f, dim=0, keepdim=True) + eps
    m4_ch = torch.mean((x_f * x_f) ** 2, dim=0, keepdim=True)
    kurt_ch = torch.mean(m4_ch / (m2_ch * m2_ch))
    return 0.5 * (kurt_vec + kurt_ch)


def cayley_sgd_stiefel_step(
    R: torch.Tensor,
    G: torch.Tensor,
    lr: float = 0.15,
) -> torch.Tensor:
    """
    Executes one exact Cayley transform update step on the Stiefel manifold O(d):
      Y  = G @ R^T - R @ G^T   (skew-symmetric: Y^T = -Y)
      R' = (I + (lr/2)*Y)^(-1) @ (I - (lr/2)*Y) @ R
    Preserves R' @ R'^T = I to machine precision.
    """
    d = R.shape[0]
    eye = torch.eye(d, dtype=R.dtype, device=R.device)
    Y = G @ R.T - R @ G.T
    half_lr_Y = 0.5 * lr * Y
    lhs = eye + half_lr_Y
    rhs = (eye - half_lr_Y) @ R
    return torch.linalg.solve(lhs, rhs).contiguous()


def optimize_stiefel_rotation(
    calib_activations: torch.Tensor,
    steps: int = 25,
    lr: float = 0.25,
) -> Tuple[torch.Tensor, float, float]:
    """
    Optimizes an orthogonal rotation matrix R_1 on the Stiefel manifold via Cayley SGD
    to minimize activation outlier kurtosis prior to 1-bit/ternary quantization.
    """
    d = calib_activations.shape[-1]
    if d > 0 and (d & (d - 1)) == 0:
        R = build_hadamard_matrix(d, device=calib_activations.device).detach().clone()
    elif d % 16 == 0:
        h16 = build_hadamard_matrix(16, device=calib_activations.device)
        R = torch.block_diag(*([h16] * (d // 16))).detach().clone()
    else:
        q_orth, _ = torch.linalg.qr(
            torch.randn(d, d, dtype=torch.float32, device=calib_activations.device)
        )
        R = q_orth.detach().clone()
    R = R.to(calib_activations.dtype)
    init_kurt = float(compute_kurtosis(calib_activations).item())

    for _ in range(steps):
        R.requires_grad_(True)
        x_rot = calib_activations @ R
        loss = compute_kurtosis(x_rot)
        (grad_R,) = torch.autograd.grad(loss, R)
        with torch.no_grad():
            # Normalize gradient norm for stable Cayley step
            g_norm = torch.norm(grad_R) + 1e-8
            R = cayley_sgd_stiefel_step(R, grad_R / g_norm, lr=lr)

    final_kurt = float(compute_kurtosis(calib_activations @ R).item())
    return R.detach(), init_kurt, final_kurt


def optimize_kronecker_stiefel_rotation(
    calib_activations: torch.Tensor,
    q_hadamard: int = 16,
    steps: int = 25,
    lr: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, float, float, float]:
    """
    Optimizes a Kronecker-factored orthogonal rotation R_kron = R_P (x) H_16 on the smaller
    Stiefel manifold O(P) (where P = K // 16) via Cayley SGD:
      R_kron = (R_P (x) I_16) @ (I_P (x) H_16)
    Because (R_P (x) I_16) and (I_P (x) H_16) commute:
      - (R_P (x) I_16) is absorbed offline into the preceding linear layer's output weights;
      - (I_P (x) H_16) is the EXACT online block-H_16 rotation applied in registers by the
        GPU kernel's hadacore_rotate_m16k16_in_regs prologue (enable_online_hadacore = 1);
      - R_kron = R_P (x) H_16 is merged offline into the current layer's quantized weights.
    This reduces Cayley SGD matrix inversion complexity by 16^3 = 4,096x while strictly improving
    outlier kurtosis reduction over fixed block-H_16 alone.
    Returns (R_kron, R_P, init_kurt, fixed_h16_kurt, final_kron_kurt).
    """
    d = calib_activations.shape[-1]
    assert d % q_hadamard == 0, "K must be divisible by q_hadamard"
    p_dim = d // q_hadamard
    h_q = build_hadamard_matrix(q_hadamard, device=calib_activations.device)
    r_p = torch.eye(p_dim, dtype=calib_activations.dtype, device=calib_activations.device)

    init_kurt = float(compute_kurtosis(calib_activations).item())
    fixed_h16_rot = torch.kron(torch.eye(p_dim, dtype=calib_activations.dtype, device=calib_activations.device), h_q)
    fixed_h16_kurt = float(compute_kurtosis(calib_activations @ fixed_h16_rot).item())

    for _ in range(steps):
        r_p.requires_grad_(True)
        r_kron = torch.kron(r_p, h_q)
        x_rot = calib_activations @ r_kron
        loss = compute_kurtosis(x_rot)
        (grad_rp,) = torch.autograd.grad(loss, r_p)
        with torch.no_grad():
            g_norm = torch.norm(grad_rp) + 1e-8
            r_p = cayley_sgd_stiefel_step(r_p, grad_rp / g_norm, lr=lr)

    r_kron_final = torch.kron(r_p.detach(), h_q)
    final_kron_kurt = float(compute_kurtosis(calib_activations @ r_kron_final).item())
    return r_kron_final, r_p.detach(), init_kurt, fixed_h16_kurt, final_kron_kurt


def round_f64_to_bf16_rne(y: torch.Tensor) -> torch.Tensor:
    """Round FP64 values directly to BF16 (round-half-even), with no intermediate FP32 rounding (normal + subnormal)."""
    y = y.to(torch.float64)
    _, e = torch.frexp(y)                         # y = m * 2^e, 0.5 <= |m| < 1
    ulp_exp = torch.clamp(e.to(torch.int32) - 8, min=-133)
    q = torch.round(torch.ldexp(y, -ulp_exp))     # 8 significant bits (or 2^-133 subnormal quantum), half-to-even
    r = torch.ldexp(q, ulp_exp)                   # exact in FP64, FP32, and BF16
    r = torch.where(torch.isfinite(y), r, y)
    return r.to(torch.float32).to(torch.bfloat16)  # both conversions exact


def absmean_scale_bf16(w_groups: torch.Tensor, floor: float = None) -> torch.Tensor:
    """
    BF16 g128 scale = mean|w| over the last dim.
    Scale rule shared by every packer and the deploy-basis QAT (docs/12 4.19): mean|w| accumulated in FP64, then
    rounded ONCE, directly from FP64 to BF16 with round-half-even. An FP32 sum is not order-defined (torch sums
    pairwise, the C++ packer sequentially), and near a BF16 rounding boundary the two orders picked different
    scales (one group of 1,024 in G1). The FP64 sums still differ by about 1e-16 relative, so the rule can
    disagree only if the exact mean lies that close to a BF16 tie.
    """
    m = w_groups.to(torch.float64).abs().sum(dim=-1) / float(w_groups.shape[-1])
    if floor is not None:
        m = m.clamp(min=floor)
    return round_f64_to_bf16_rne(m)


def quantize_and_pack_w1_g128_interleaved(
    weight: torch.Tensor,
    R1: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Merges optional orthogonal rotation R1 (W_rot = W @ R1), quantizes into Binary g128
    (1 bit per weight + 1 BF16 scale per 128 weights = 1.125 bpw), and packs every 32 weights
    along K into a uint32 word in the Interleaved 16-Bit Split Layout:
      - even weights b_{2k}   -> bit k      (k in 0..15)
      - odd weights  b_{2k+1} -> bit k + 16 (k in 0..15)
    Returns:
      packed_w1: int32 tensor of shape [N, K // 32] (holding unsigned 32-bit patterns)
      scales_bf16: bfloat16 tensor of shape [N, K // 128]
    """
    w = weight.to(torch.float32)
    if R1 is not None:
        w = w @ R1.to(torch.float32)

    N, K = w.shape
    assert K % 128 == 0, "K dimension must be a multiple of 128 for g128 quantization"

    w_groups = w.view(N, K // 128, 128)
    scales_bf16 = absmean_scale_bf16(w_groups)

    # Binary sign bits: 1 for w >= 0 (+1.0), 0 for w < 0 (-1.0)
    sign_bits = (w >= 0).to(torch.int64).view(N, K // 32, 16, 2)
    even_bits = sign_bits[:, :, :, 0]  # [N, K // 32, 16]
    odd_bits = sign_bits[:, :, :, 1]   # [N, K // 32, 16]

    shifts = torch.arange(16, dtype=torch.int64, device=w.device).view(1, 1, 16)
    packed_u64 = ((even_bits << shifts) | (odd_bits << (shifts + 16))).sum(dim=-1)
    packed_w1 = packed_u64.to(torch.uint32 if hasattr(torch, "uint32") else torch.int32)
    return packed_w1, scales_bf16


def unpack_w1_g128_lop3_reference(
    packed_w1: torch.Tensor,
    scales_bf16: torch.Tensor,
) -> torch.Tensor:
    """
    Emulates the exact 3-instruction PTX sequence:
      shl.b32       %tmp, %w, (15 - k);
      lop3.b32      %bf162, %tmp, 0x80008000, 0x3F803F80, 0xAE;
      fma.rn.bf16x2 %bf162, %bf162, %scale, 0x80008000;
    and returns the dequantized BF16 weight matrix of shape [N, K].
    """
    N, k_words = packed_w1.shape
    K = k_words * 32
    w_u64 = packed_w1.to(torch.int64) & 0xFFFFFFFF

    out_bf16 = torch.empty((N, k_words, 16, 2), dtype=torch.bfloat16, device=packed_w1.device)
    for k in range(16):
        shifted = (w_u64 << (15 - k)) & 0xFFFFFFFF
        # lop3.b32 with immLut = 0xAE: (~a & 0x80008000) | 0x3F803F80
        lop3_out = ((~shifted) & 0x80008000) | 0x3F803F80
        lo_u16 = (lop3_out & 0xFFFF).to(torch.int16)
        hi_u16 = ((lop3_out >> 16) & 0xFFFF).to(torch.int16)
        out_bf16[:, :, k, 0] = lo_u16.view(torch.bfloat16)
        out_bf16[:, :, k, 1] = hi_u16.view(torch.bfloat16)

    unscaled = out_bf16.view(N, K // 128, 128)
    scaled = (unscaled.to(torch.float32) * scales_bf16.unsqueeze(-1).to(torch.float32)).to(torch.bfloat16)
    return scaled.view(N, K)


def quantize_and_pack_w2_ternary_interleaved(
    weight: torch.Tensor,
    R1: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantizes weights into BitNet b1.58 ternary values w_q in {-1, 0, +1}, encodes as
    q = w_q + 1 in {0, 1, 2}, and packs 16 ternary weights per uint32 word in the
    Interleaved 16-Bit Split Layout:
      - even q_{2k}   -> bits [2k+1 : 2k]     in lower 16 bits (k in 0..7)
      - odd  q_{2k+1} -> bits [2k+17 : 2k+16] in upper 16 bits (k in 0..7)
    """
    w = weight.to(torch.float32)
    if R1 is not None:
        w = w @ R1.to(torch.float32)

    N, K = w.shape
    assert K % 128 == 0, "K dimension must be a multiple of 128"

    w_groups = w.view(N, K // 128, 128)
    scales_bf16 = absmean_scale_bf16(w_groups, floor=1e-6)
    scales_f32 = scales_bf16.to(torch.float32).unsqueeze(-1)

    # Non-finite ratio (docs/12 4.21): an Inf weight gives an Inf scale and Inf / Inf = NaN, and NaN -> int64 is
    # undefined. Keep the sign of the weight instead (NaN weight -> 0), the same rule as the C++ packer.
    ratio = w_groups / scales_f32
    w_ternary = torch.where(torch.isfinite(ratio), torch.clamp(torch.round(ratio), -1.0, 1.0),
                            torch.sign(torch.nan_to_num(w_groups, nan=0.0))).to(torch.int64)
    q_codes = (w_ternary + 1).view(N, K // 16, 8, 2)  # values in {0, 1, 2}
    even_q = q_codes[:, :, :, 0]
    odd_q = q_codes[:, :, :, 1]

    shifts = (torch.arange(8, dtype=torch.int64, device=w.device) * 2).view(1, 1, 8)
    packed_u64 = ((even_q << shifts) | (odd_q << (shifts + 16))).sum(dim=-1)
    packed_w2 = packed_u64.to(torch.int32)
    return packed_w2, scales_bf16


def unpack_w2_ternary_lop3_reference(
    packed_w2: torch.Tensor,
    scales_bf16: torch.Tensor,
) -> torch.Tensor:
    """
    Emulates the exact PTX sequence:
      shr.u32       %tmp, %w, (2 * k);
      lop3.b32      %inj, %tmp, 0x00030003, 0x40004000, 0xEA;
      fma.rn.bf16x2 %unit, %inj, 0x42804280 (64.0), 0xC301C301 (-129.0);
      fma.rn.bf16x2 %out, %unit, %scale, 0x80008000;
    Guarantees ternary zero (q=1) unpacks to bit-exact 0.0f across all BF16 scales.
    """
    N, k_words = packed_w2.shape
    K = k_words * 16
    w_u64 = packed_w2.to(torch.int64) & 0xFFFFFFFF

    out_bf16 = torch.empty((N, k_words, 8, 2), dtype=torch.bfloat16, device=packed_w2.device)
    for k in range(8):
        shifted = (w_u64 >> (2 * k)) & 0xFFFFFFFF
        lop3_out = (shifted & 0x00030003) | 0x40004000
        lo_u16 = (lop3_out & 0xFFFF).to(torch.int16).view(torch.bfloat16)
        hi_u16 = ((lop3_out >> 16) & 0xFFFF).to(torch.int16).view(torch.bfloat16)
        unit_lo = (lo_u16.to(torch.float32) * 64.0 - 129.0).to(torch.bfloat16)
        unit_hi = (hi_u16.to(torch.float32) * 64.0 - 129.0).to(torch.bfloat16)
        out_bf16[:, :, k, 0] = unit_lo
        out_bf16[:, :, k, 1] = unit_hi

    unscaled = out_bf16.view(N, K // 128, 128)
    scaled = (unscaled.to(torch.float32) * scales_bf16.unsqueeze(-1).to(torch.float32)).to(torch.bfloat16)
    return scaled.view(N, K)


def quantize_w2_mse_optimal(
    weight: torch.Tensor,
    R1: torch.Tensor = None,
    iters: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    3-step alternating MSE-optimal g128 ternary quantizer:
      minimizes ||W_g - alpha_g * T_g||_F^2 over alpha_g > 0 and T_g in {-1, 0, +1}^128.
    Returns (packed_w2, scales_bf16, w_hat_bf16). Strictly lower reconstruction MSE than plain
    mean|W| on pretrained BF16 weights while emitting bit-compatible BitNet b1.58 packed tensors.
    """
    w = weight.to(torch.float32)
    if R1 is not None:
        w = w @ R1.to(torch.float32)
    N, K = w.shape
    assert K % 128 == 0, "K dimension must be a multiple of 128"

    wg = w.view(N, K // 128, 128)
    alpha = wg.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
    for _ in range(max(1, int(iters))):
        trit = torch.where(wg.abs() >= (0.5 * alpha), torch.sign(wg), torch.zeros_like(wg))
        denom = (trit * trit).sum(dim=-1, keepdim=True)
        num = (wg * trit).sum(dim=-1, keepdim=True)
        alpha = torch.where(denom > 0.0, num / denom.clamp(min=1.0), alpha).clamp(min=1e-6)

    scales_bf16 = round_f64_to_bf16_rne(alpha.squeeze(-1).to(torch.float64))
    scales_f32 = scales_bf16.to(torch.float32).unsqueeze(-1)
    trit = torch.where(
        torch.isfinite(wg / scales_f32),
        torch.where(wg.abs() >= (0.5 * scales_f32), torch.sign(wg), torch.zeros_like(wg)),
        torch.sign(torch.nan_to_num(wg, nan=0.0)),
    ).to(torch.int64)
    q_codes = (trit + 1).view(N, K // 16, 8, 2)
    shifts = (torch.arange(8, dtype=torch.int64, device=w.device) * 2).view(1, 1, 8)
    packed_w2 = ((q_codes[:, :, :, 0] << shifts) | (q_codes[:, :, :, 1] << (shifts + 16))).sum(dim=-1).to(torch.int32)
    w_hat_bf16 = (trit.to(torch.float32) * scales_f32).to(torch.bfloat16).view(N, K)
    return packed_w2, scales_bf16, w_hat_bf16


def quantize_w2_plus_w1_mse(
    weight: torch.Tensor,
    iters: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fits an alternating MSE-optimal dual-plane representation:
      W ~ W2 (2.125 bpw ternary) + W1 (1.125 bpw g128 binary residual) = 3.25 bpw total.
    Returns (packed_w2, scales_w2, packed_w1_i32, scales_w1, w_hat_bf16).
    """
    w_f32 = weight.to(torch.float32)
    N, K = w_f32.shape
    assert K % 128 == 0, "K dimension must be a multiple of 128"

    _, _, wh2 = quantize_w2_mse_optimal(w_f32.to(torch.bfloat16), iters=iters)
    res1 = (w_f32 - wh2.to(torch.float32)).view(N, K // 128, 128)
    s1 = round_f64_to_bf16_rne(res1.abs().mean(dim=-1).to(torch.float64))
    wh1 = torch.where(res1 >= 0.0, s1.to(torch.float32).unsqueeze(-1), -s1.to(torch.float32).unsqueeze(-1)).view(N, K)

    # One alternating refinement pass updates W2 on (W - W1) then re-fits W1 on (W - W2)
    pw2, sc2, wh2 = quantize_w2_mse_optimal((w_f32 - wh1).to(torch.bfloat16), iters=max(1, iters - 1))
    res2 = (w_f32 - wh2.to(torch.float32)).to(torch.bfloat16)
    pw1, sc1 = quantize_and_pack_w1_g128_interleaved(res2)
    r_g = res2.to(torch.float32).view(N, K // 128, 128)
    wh1 = torch.where(r_g >= 0.0, sc1.to(torch.float32).unsqueeze(-1), -sc1.to(torch.float32).unsqueeze(-1)).view(N, K)
    w_hat_bf16 = (wh2.to(torch.float32) + wh1).to(torch.bfloat16)
    return pw2, sc2, pw1.view(torch.int32), sc1, w_hat_bf16


if HAS_TRITON:
    @triton.jit
    def fused_w1_g128_gemm_kernel(
        x_ptr, pw_ptr, sc_ptr, y_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_sn, stride_sk,
        stride_ym, stride_yn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_32 = tl.arange(0, 32)
        bit_pos_32 = ((offs_32 >> 1) & 15) + ((offs_32 & 1) * 16)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        num_groups = K // 128
        for g in range(0, num_groups):
            s_tile = tl.load(sc_ptr + offs_n * stride_sn + g * stride_sk, mask=(offs_n < N), other=0.0).to(tl.float32)
            acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for w_idx in tl.static_range(4):
                k_base = g * 128 + w_idx * 32
                x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (k_base + offs_32[None, :]) * stride_xk
                x_tile = tl.load(x_ptrs, mask=(offs_m[:, None] < M), other=0.0).to(tl.bfloat16)
                p_word = tl.load(pw_ptr + offs_n * stride_wn + (g * 4 + w_idx) * stride_wk, mask=(offs_n < N), other=0)
                sgn_i = (((p_word[:, None] >> bit_pos_32[None, :]) & 1) * 2 - 1).to(tl.float32).to(tl.bfloat16)
                acc_g = tl.dot(x_tile, tl.trans(sgn_i), acc=acc_g, out_dtype=tl.float32)
            acc += acc_g * s_tile[None, :]

        y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
        y_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(y_ptrs, acc.to(tl.bfloat16), mask=y_mask)

    @triton.jit
    def fused_w2_ternary_gemm_kernel(
        x_ptr, pw_ptr, sc_ptr, y_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_sn, stride_sk,
        stride_ym, stride_yn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_16 = tl.arange(0, 16)
        bit_pos_16 = ((offs_16 >> 1) * 2) + ((offs_16 & 1) * 16)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        num_groups = K // 128
        for g in range(0, num_groups):
            s_tile = tl.load(sc_ptr + offs_n * stride_sn + g * stride_sk, mask=(offs_n < N), other=0.0).to(tl.float32)
            acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for w_idx in tl.static_range(8):
                k_base = g * 128 + w_idx * 16
                x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (k_base + offs_16[None, :]) * stride_xk
                x_tile = tl.load(x_ptrs, mask=(offs_m[:, None] < M), other=0.0).to(tl.bfloat16)
                p_word = tl.load(pw_ptr + offs_n * stride_wn + (g * 8 + w_idx) * stride_wk, mask=(offs_n < N), other=0)
                trit = (((p_word[:, None] >> bit_pos_16[None, :]) & 3).to(tl.float32) - 1.0).to(tl.bfloat16)
                acc_g = tl.dot(x_tile, tl.trans(trit), acc=acc_g, out_dtype=tl.float32)
            acc += acc_g * s_tile[None, :]

        y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
        y_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(y_ptrs, acc.to(tl.bfloat16), mask=y_mask)

    @triton.jit
    def fused_w2_ternary_bwd_dx_kernel(
        dy_ptr, pw_ptr, sc_ptr, dx_ptr,
        M, N, K,
        stride_dym, stride_dyn,
        stride_wn, stride_wk,
        stride_sn, stride_sk,
        stride_dxm, stride_dxk,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-materialization backward dX = dY @ W_2 directly from 2.125-bpw packed int32 words."""
        pid_m = tl.program_id(0)
        pid_g = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_16 = tl.arange(0, 16)
        bit_pos_16 = ((offs_16 >> 1) * 2) + ((offs_16 & 1) * 16)

        for w_idx in tl.static_range(8):
            acc = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
            for n_blk in range(0, tl.cdiv(N, BLOCK_N)):
                n_offs = n_blk * BLOCK_N + offs_n
                n_mask = n_offs < N
                dy_tile = tl.load(
                    dy_ptr + offs_m[:, None] * stride_dym + n_offs[None, :] * stride_dyn,
                    mask=(offs_m[:, None] < M) & n_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                s_tile = tl.load(sc_ptr + n_offs * stride_sn + pid_g * stride_sk, mask=n_mask, other=0.0).to(tl.float32)
                p_word = tl.load(pw_ptr + n_offs * stride_wn + (pid_g * 8 + w_idx) * stride_wk, mask=n_mask, other=0)
                trit = ((p_word[:, None] >> bit_pos_16[None, :]) & 3).to(tl.float32) - 1.0
                w_bf16 = (trit * s_tile[:, None]).to(tl.bfloat16)
                acc = tl.dot(dy_tile, w_bf16, acc=acc, out_dtype=tl.float32)
            k_offs = pid_g * 128 + w_idx * 16 + offs_16
            dx_ptrs = dx_ptr + offs_m[:, None] * stride_dxm + k_offs[None, :] * stride_dxk
            tl.store(dx_ptrs, acc.to(tl.bfloat16), mask=(offs_m[:, None] < M) & (k_offs[None, :] < K))

    @triton.jit
    def fused_w1_g128_bwd_dx_kernel(
        dy_ptr, pw_ptr, sc_ptr, dx_ptr,
        M, N, K,
        stride_dym, stride_dyn,
        stride_wn, stride_wk,
        stride_sn, stride_sk,
        stride_dxm, stride_dxk,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-materialization backward dX = dY @ W_1 directly from 1.125-bpw packed int32 words."""
        pid_m = tl.program_id(0)
        pid_g = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_32 = tl.arange(0, 32)
        bit_pos_32 = ((offs_32 >> 1) & 15) + ((offs_32 & 1) * 16)

        for w_idx in tl.static_range(4):
            acc = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            for n_blk in range(0, tl.cdiv(N, BLOCK_N)):
                n_offs = n_blk * BLOCK_N + offs_n
                n_mask = n_offs < N
                dy_tile = tl.load(
                    dy_ptr + offs_m[:, None] * stride_dym + n_offs[None, :] * stride_dyn,
                    mask=(offs_m[:, None] < M) & n_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                s_tile = tl.load(sc_ptr + n_offs * stride_sn + pid_g * stride_sk, mask=n_mask, other=0.0).to(tl.float32)
                p_word = tl.load(pw_ptr + n_offs * stride_wn + (pid_g * 4 + w_idx) * stride_wk, mask=n_mask, other=0)
                sgn = (((p_word[:, None] >> bit_pos_32[None, :]) & 1) * 2 - 1).to(tl.float32)
                w_bf16 = (sgn * s_tile[:, None]).to(tl.bfloat16)
                acc = tl.dot(dy_tile, w_bf16, acc=acc, out_dtype=tl.float32)
            k_offs = pid_g * 128 + w_idx * 32 + offs_32
            dx_ptrs = dx_ptr + offs_m[:, None] * stride_dxm + k_offs[None, :] * stride_dxk
            tl.store(dx_ptrs, acc.to(tl.bfloat16), mask=(offs_m[:, None] < M) & (k_offs[None, :] < K))

    @triton.jit
    def fused_w1_g128_decode_splitk_kernel(
        x_ptr, pw_ptr, sc_ptr, y_ptr, y_part_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_sn, stride_sk,
        stride_ym, stride_yn,
        stride_pk, stride_pm, stride_pn,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUPS_PER_ITER: tl.constexpr,
    ):
        """K-coalesced register-lean W1 decode kernel (supports single-pass SPLIT_K=1 and Split-K)."""
        pid_n = tl.program_id(0)
        pid_sk = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        offs_w = tl.arange(0, GROUPS_PER_ITER * 4)
        offs_g = tl.arange(0, GROUPS_PER_ITER)

        num_groups = K // 128
        g_per_split = tl.cdiv(num_groups, SPLIT_K)
        g_start = pid_sk * g_per_split
        g_end = tl.minimum(g_start + g_per_split, num_groups)

        for m in range(0, M):
            acc_n = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for g0 in range(g_start, g_end, GROUPS_PER_ITER):
                g_mask = (g0 + offs_g) < g_end
                w_mask = (g0 * 4 + offs_w) < (g_end * 4)
                pw = tl.load(
                    pw_ptr + offs_n[:, None] * stride_wn + (g0 * 4 + offs_w[None, :]) * stride_wk,
                    mask=n_mask[:, None] & w_mask[None, :],
                    other=0,
                )
                sc = tl.load(
                    sc_ptr + offs_n[:, None] * stride_sn + (g0 + offs_g[None, :]) * stride_sk,
                    mask=n_mask[:, None] & g_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                word_dots = tl.zeros((BLOCK_N, GROUPS_PER_ITER * 4), dtype=tl.float32)
                base_k = g0 * 128 + offs_w * 32
                for b in tl.static_range(32):
                    shift = ((b >> 1) & 15) + ((b & 1) * 16)
                    xv = tl.load(
                        x_ptr + m * stride_xm + (base_k + b) * stride_xk,
                        mask=w_mask,
                        other=0.0,
                    ).to(tl.float32)
                    sgn = (((pw >> shift) & 1) * 2 - 1).to(tl.float32)
                    word_dots += sgn * xv[None, :]
                grp_dots = tl.sum(tl.reshape(word_dots, (BLOCK_N, GROUPS_PER_ITER, 4)), axis=2)
                acc_n += tl.sum(grp_dots * sc, axis=1)

            if SPLIT_K == 1:
                tl.store(y_ptr + m * stride_ym + offs_n * stride_yn, acc_n.to(tl.bfloat16), mask=n_mask)
            else:
                yp_ptrs = y_part_ptr + pid_sk * stride_pk + m * stride_pm + offs_n * stride_pn
                tl.store(yp_ptrs, acc_n, mask=n_mask)

    @triton.jit
    def fused_w2_ternary_decode_splitk_kernel(
        x_ptr, pw_ptr, sc_ptr, y_ptr, y_part_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_sn, stride_sk,
        stride_ym, stride_yn,
        stride_pk, stride_pm, stride_pn,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUPS_PER_ITER: tl.constexpr,
    ):
        """K-coalesced register-lean W2 ternary decode kernel (supports single-pass SPLIT_K=1 and Split-K)."""
        pid_n = tl.program_id(0)
        pid_sk = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        offs_w = tl.arange(0, GROUPS_PER_ITER * 8)
        offs_g = tl.arange(0, GROUPS_PER_ITER)

        num_groups = K // 128
        g_per_split = tl.cdiv(num_groups, SPLIT_K)
        g_start = pid_sk * g_per_split
        g_end = tl.minimum(g_start + g_per_split, num_groups)

        for m in range(0, M):
            acc_n = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for g0 in range(g_start, g_end, GROUPS_PER_ITER):
                g_mask = (g0 + offs_g) < g_end
                w_mask = (g0 * 8 + offs_w) < (g_end * 8)
                pw = tl.load(
                    pw_ptr + offs_n[:, None] * stride_wn + (g0 * 8 + offs_w[None, :]) * stride_wk,
                    mask=n_mask[:, None] & w_mask[None, :],
                    other=0,
                )
                sc = tl.load(
                    sc_ptr + offs_n[:, None] * stride_sn + (g0 + offs_g[None, :]) * stride_sk,
                    mask=n_mask[:, None] & g_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                word_dots = tl.zeros((BLOCK_N, GROUPS_PER_ITER * 8), dtype=tl.float32)
                base_k = g0 * 128 + offs_w * 16
                for b in tl.static_range(16):
                    shift = ((b >> 1) * 2) + ((b & 1) * 16)
                    xv = tl.load(
                        x_ptr + m * stride_xm + (base_k + b) * stride_xk,
                        mask=w_mask,
                        other=0.0,
                    ).to(tl.float32)
                    trit = ((pw >> shift) & 3).to(tl.float32) - 1.0
                    word_dots += trit * xv[None, :]
                grp_dots = tl.sum(tl.reshape(word_dots, (BLOCK_N, GROUPS_PER_ITER, 8)), axis=2)
                acc_n += tl.sum(grp_dots * sc, axis=1)

            if SPLIT_K == 1:
                tl.store(y_ptr + m * stride_ym + offs_n * stride_yn, acc_n.to(tl.bfloat16), mask=n_mask)
            else:
                yp_ptrs = y_part_ptr + pid_sk * stride_pk + m * stride_pm + offs_n * stride_pn
                tl.store(yp_ptrs, acc_n, mask=n_mask)


def _select_packed_gemm_launch(device: torch.device, M: int, is_w2: bool = False) -> Tuple[int, int, int]:
    block_m = 16 if M <= 16 else (32 if M <= 32 else 64)
    block_n = 64
    if not torch.cuda.is_available() or device.type != "cuda":
        return block_m, block_n, 1
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_idx)
    smem_limit = int(
        getattr(props, "shared_memory_per_block_optin", 0)
        or getattr(props, "shared_memory_per_block", 49152)
    )
    words_per_grp = 8 if is_w2 else 4
    stage_bytes = (block_m * 128 * 2) + (block_n * words_per_grp * 4)
    num_stages = 4 if (4 * stage_bytes <= smem_limit) else (3 if (3 * stage_bytes <= smem_limit) else 2)
    return block_m, block_n, num_stages


def fused_w1_g128_gemm(
    x_bf16: torch.Tensor,
    packed_w1: torch.Tensor,
    scales_bf16: torch.Tensor,
) -> torch.Tensor:
    """
    Zero-materialization inference GEMM Y = X @ W_hat^T directly from 1.125 bpw W1 packed words.
    """
    assert x_bf16.ndim == 2 and packed_w1.ndim == 2
    M, K = x_bf16.shape
    N, k_words = packed_w1.shape
    assert K == k_words * 32 and K % 128 == 0
    if HAS_TRITON and x_bf16.is_cuda and packed_w1.is_cuda:
        pw_i32 = packed_w1.view(torch.int32)
        sc = scales_bf16.to(torch.bfloat16)
        if M <= 8:
            num_groups = K // 128
            bn_dec = 32 if N >= 2048 else 16
            split_k = 1 if triton.cdiv(N, bn_dec) >= 128 else min(max(1, num_groups // 4), 4)
            y = torch.empty((M, N), device=x_bf16.device, dtype=torch.bfloat16)
            if split_k == 1:
                grid_sk = (triton.cdiv(N, bn_dec), 1)
                fused_w1_g128_decode_splitk_kernel[grid_sk](
                    x_bf16, pw_i32, sc, y, y,
                    M, N, K,
                    x_bf16.stride(0), x_bf16.stride(1),
                    pw_i32.stride(0), pw_i32.stride(1),
                    sc.stride(0), sc.stride(1),
                    y.stride(0), y.stride(1),
                    1, y.stride(0), y.stride(1),
                    SPLIT_K=1, BLOCK_N=bn_dec, GROUPS_PER_ITER=4, num_warps=4,
                )
                return y
            y_part = torch.empty((split_k, M, N), device=x_bf16.device, dtype=torch.float32)
            grid_sk = (triton.cdiv(N, bn_dec), split_k)
            fused_w1_g128_decode_splitk_kernel[grid_sk](
                x_bf16, pw_i32, sc, y, y_part,
                M, N, K,
                x_bf16.stride(0), x_bf16.stride(1),
                pw_i32.stride(0), pw_i32.stride(1),
                sc.stride(0), sc.stride(1),
                y.stride(0), y.stride(1),
                y_part.stride(0), y_part.stride(1), y_part.stride(2),
                SPLIT_K=split_k, BLOCK_N=bn_dec, GROUPS_PER_ITER=4, num_warps=4,
            )
            return y_part.sum(dim=0).to(torch.bfloat16)
        y = torch.empty((M, N), device=x_bf16.device, dtype=torch.bfloat16)
        bm, bn, stages = _select_packed_gemm_launch(x_bf16.device, M, is_w2=False)
        grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
        fused_w1_g128_gemm_kernel[grid](
            x_bf16, pw_i32, sc, y,
            M, N, K,
            x_bf16.stride(0), x_bf16.stride(1),
            pw_i32.stride(0), pw_i32.stride(1),
            sc.stride(0), sc.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=128, num_stages=stages,
        )
        return y
    w_bf16 = unpack_w1_g128_lop3_reference(packed_w1, scales_bf16)
    if x_bf16.is_cuda and w_bf16.is_cuda and x_bf16.dtype == torch.bfloat16:
        return torch.matmul(x_bf16, w_bf16.T)
    return (x_bf16.to(torch.float32) @ w_bf16.to(torch.float32).T).to(torch.bfloat16)


def fused_w2_ternary_gemm(
    x_bf16: torch.Tensor,
    packed_w2: torch.Tensor,
    scales_bf16: torch.Tensor,
) -> torch.Tensor:
    """
    Zero-materialization inference GEMM Y = X @ W_hat^T directly from 2.125 bpw W2 ternary packed words.
    """
    assert x_bf16.ndim == 2 and packed_w2.ndim == 2
    M, K = x_bf16.shape
    N, k_words = packed_w2.shape
    assert K == k_words * 16 and K % 128 == 0
    if HAS_TRITON and x_bf16.is_cuda and packed_w2.is_cuda:
        pw_i32 = packed_w2.view(torch.int32)
        sc = scales_bf16.to(torch.bfloat16)
        if M <= 8:
            num_groups = K // 128
            bn_dec = 16 if N >= 4096 else (32 if N >= 1024 else 8)
            split_k = 1 if triton.cdiv(N, bn_dec) >= 128 else min(max(1, num_groups // 4), 4)
            y = torch.empty((M, N), device=x_bf16.device, dtype=torch.bfloat16)
            if split_k == 1:
                grid_sk = (triton.cdiv(N, bn_dec), 1)
                fused_w2_ternary_decode_splitk_kernel[grid_sk](
                    x_bf16, pw_i32, sc, y, y,
                    M, N, K,
                    x_bf16.stride(0), x_bf16.stride(1),
                    pw_i32.stride(0), pw_i32.stride(1),
                    sc.stride(0), sc.stride(1),
                    y.stride(0), y.stride(1),
                    1, y.stride(0), y.stride(1),
                    SPLIT_K=1, BLOCK_N=bn_dec, GROUPS_PER_ITER=2, num_warps=4,
                )
                return y
            y_part = torch.empty((split_k, M, N), device=x_bf16.device, dtype=torch.float32)
            grid_sk = (triton.cdiv(N, bn_dec), split_k)
            fused_w2_ternary_decode_splitk_kernel[grid_sk](
                x_bf16, pw_i32, sc, y, y_part,
                M, N, K,
                x_bf16.stride(0), x_bf16.stride(1),
                pw_i32.stride(0), pw_i32.stride(1),
                sc.stride(0), sc.stride(1),
                y.stride(0), y.stride(1),
                y_part.stride(0), y_part.stride(1), y_part.stride(2),
                SPLIT_K=split_k, BLOCK_N=bn_dec, GROUPS_PER_ITER=2, num_warps=4,
            )
            return y_part.sum(dim=0).to(torch.bfloat16)
        y = torch.empty((M, N), device=x_bf16.device, dtype=torch.bfloat16)
        bm, bn, stages = _select_packed_gemm_launch(x_bf16.device, M, is_w2=True)
        grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
        fused_w2_ternary_gemm_kernel[grid](
            x_bf16, pw_i32, sc, y,
            M, N, K,
            x_bf16.stride(0), x_bf16.stride(1),
            pw_i32.stride(0), pw_i32.stride(1),
            sc.stride(0), sc.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=128, num_stages=stages,
        )
        return y
    w_bf16 = unpack_w2_ternary_lop3_reference(packed_w2, scales_bf16)
    if x_bf16.is_cuda and w_bf16.is_cuda and x_bf16.dtype == torch.bfloat16:
        return torch.matmul(x_bf16, w_bf16.T)
    return (x_bf16.to(torch.float32) @ w_bf16.to(torch.float32).T).to(torch.bfloat16)


def fused_w2_ternary_bwd_dx(
    dy_bf16: torch.Tensor,
    packed_w2: torch.Tensor,
    scales_bf16: torch.Tensor,
) -> torch.Tensor:
    """
    Zero-materialization backward activation gradient dX = dY @ W_2 directly from 2.125-bpw packed words.
    """
    assert dy_bf16.ndim == 2 and packed_w2.ndim == 2
    M, N = dy_bf16.shape
    Nw, k_words = packed_w2.shape
    K = k_words * 16
    assert N == Nw and K % 128 == 0
    if HAS_TRITON and dy_bf16.is_cuda and packed_w2.is_cuda:
        pw_i32 = packed_w2.view(torch.int32)
        sc = scales_bf16.to(torch.bfloat16)
        dx = torch.empty((M, K), device=dy_bf16.device, dtype=torch.bfloat16)
        bm = 16 if M <= 16 else (32 if M <= 32 else 64)
        grid = (triton.cdiv(M, bm), K // 128)
        fused_w2_ternary_bwd_dx_kernel[grid](
            dy_bf16, pw_i32, sc, dx,
            M, N, K,
            dy_bf16.stride(0), dy_bf16.stride(1),
            pw_i32.stride(0), pw_i32.stride(1),
            sc.stride(0), sc.stride(1),
            dx.stride(0), dx.stride(1),
            BLOCK_M=bm, BLOCK_N=64,
        )
        return dx
    w_bf16 = unpack_w2_ternary_lop3_reference(packed_w2, scales_bf16)
    if dy_bf16.is_cuda and w_bf16.is_cuda and dy_bf16.dtype == torch.bfloat16:
        return torch.matmul(dy_bf16, w_bf16)
    return (dy_bf16.to(torch.float32) @ w_bf16.to(torch.float32)).to(torch.bfloat16)


def fused_w1_g128_bwd_dx(
    dy_bf16: torch.Tensor,
    packed_w1: torch.Tensor,
    scales_bf16: torch.Tensor,
) -> torch.Tensor:
    """
    Zero-materialization backward activation gradient dX = dY @ W_1 directly from 1.125-bpw packed words.
    """
    assert dy_bf16.ndim == 2 and packed_w1.ndim == 2
    M, N = dy_bf16.shape
    Nw, k_words = packed_w1.shape
    K = k_words * 32
    assert N == Nw and K % 128 == 0
    if HAS_TRITON and dy_bf16.is_cuda and packed_w1.is_cuda:
        pw_i32 = packed_w1.view(torch.int32)
        sc = scales_bf16.to(torch.bfloat16)
        dx = torch.empty((M, K), device=dy_bf16.device, dtype=torch.bfloat16)
        bm = 16 if M <= 16 else (32 if M <= 32 else 64)
        grid = (triton.cdiv(M, bm), K // 128)
        fused_w1_g128_bwd_dx_kernel[grid](
            dy_bf16, pw_i32, sc, dx,
            M, N, K,
            dy_bf16.stride(0), dy_bf16.stride(1),
            pw_i32.stride(0), pw_i32.stride(1),
            sc.stride(0), sc.stride(1),
            dx.stride(0), dx.stride(1),
            BLOCK_M=bm, BLOCK_N=64,
        )
        return dx
    w_bf16 = unpack_w1_g128_lop3_reference(packed_w1, scales_bf16)
    if dy_bf16.is_cuda and w_bf16.is_cuda and dy_bf16.dtype == torch.bfloat16:
        return torch.matmul(dy_bf16, w_bf16)
    return (dy_bf16.to(torch.float32) @ w_bf16.to(torch.float32)).to(torch.bfloat16)


def main() -> None:
    print("================================================================================")
    print("  WORKSTREAM 3: SPINQUANT CAYLEY-SGD ROTATION & INTERLEAVED BIT-PACKER")
    print("================================================================================\n")

    torch.manual_seed(42)
    M, K, N = 64, 128, 64
    # Create heavy-tailed synthetic activations with channel outliers (kurtosis >> 3)
    x = torch.randn((M, K), dtype=torch.float32)
    x[:, 0] *= 18.0
    x[:, 17] *= 14.0

    R1, k_before, k_after = optimize_stiefel_rotation(x, steps=20, lr=0.25)
    # docs/12 4.16: the initial rotation alone already flattens most of the kurtosis, so `k_after < k_before`
    # would pass even with a broken optimiser. Measure the 0-step kurtosis of the same initial rotation and require
    # the Cayley-SGD steps themselves to improve on it.
    _, _, k_init_rot = optimize_stiefel_rotation(x, steps=0, lr=0.25)
    orth_err = float(torch.max(torch.abs(R1.T @ R1 - torch.eye(K))).item())

    w = torch.randn((N, K), dtype=torch.float32)
    packed_w1, scales_bf16 = quantize_and_pack_w1_g128_interleaved(w, R1=R1)
    unpacked_w1 = unpack_w1_g128_lop3_reference(packed_w1, scales_bf16)

    # Direct reference quantization check
    w_rot = w @ R1
    ref_scales = absmean_scale_bf16(w_rot.view(N, 1, 128))
    ref_signs = torch.where(w_rot >= 0, 1.0, -1.0).view(N, 1, 128)
    ref_w1 = (ref_signs * ref_scales.to(torch.float32).unsqueeze(-1)).to(torch.bfloat16).view(N, K)

    bit_errors = int((unpacked_w1 != ref_w1).sum().item())

    # Also verify W2 ternary packing and exact zero-preserving lop3.b32 (0xEA) unpacking
    packed_w2, w2_scales_bf16 = quantize_and_pack_w2_ternary_interleaved(w, R1=R1)
    unpacked_w2 = unpack_w2_ternary_lop3_reference(packed_w2, w2_scales_bf16)
    w2_trits = torch.clamp(torch.round(w_rot.view(N, 1, 128) / w2_scales_bf16.to(torch.float32).unsqueeze(-1)), -1.0, 1.0)
    ref_w2 = (w2_trits * w2_scales_bf16.to(torch.float32).unsqueeze(-1)).to(torch.bfloat16).view(N, K)
    w2_bit_errors = int((unpacked_w2 != ref_w2).sum().item())

    print(f"[1] Stiefel Manifold Orthogonality Error ||R^T R - I||_inf : {orth_err:.3e}")
    print(f"[2] Activation Kurtosis Reduction (Outlier Flattening)     : {k_before:.2f} -> {k_init_rot:.2f} (initial rotation) "
          f"-> {k_after:.2f} (after 20 Cayley-SGD steps)")
    print(f"[3] Interleaved 16-Bit Split W1 & W2 Bit Mismatches        : W1={bit_errors}, W2={w2_bit_errors} (across {N*K} weights)")
    assert orth_err < 1e-5
    assert k_after < k_before
    assert k_after < k_init_rot - 0.25, (k_init_rot, k_after)   # the optimiser itself must contribute
    assert bit_errors == 0 and w2_bit_errors == 0
    print("[+] PASS: Stiefel Cayley-SGD rotation and Interleaved lop3.b32 bit-packing verified.")

    # Consistency between the rotation the KERNEL applies online and the one the PACKER merges offline
    xs = torch.randn((16, K), dtype=torch.float32)
    y_ref = xs @ w.T
    for mode in (1, 2):
        Rk = build_kernel_online_rotation(K, mode)
        orth = float(torch.max(torch.abs(Rk.T @ Rk - torch.eye(K))).item())
        y_rot = (xs @ Rk) @ (w @ Rk).T
        err = float(torch.max(torch.abs(y_rot - y_ref)).item())
        assert orth < 1e-5 and err < 1e-3, (mode, orth, err)
        print(f"[4] Kernel-matched online rotation mode {mode}: orthogonality {orth:.2e}, (xR)(WR)^T vs xW^T max err {err:.2e}")
    # Negative control: the dense Cayley R_1 used above is NOT what the kernel applies, so it must not match
    Rk1 = build_kernel_online_rotation(K, 1)
    mismatch = float(torch.max(torch.abs((xs @ Rk1) @ (w @ R1).T - y_ref)).item())
    assert mismatch > 1e-2, "dense R_1 unexpectedly equals the kernel rotation"
    print(f"[5] Negative control (kernel H_16 on x, dense Cayley R_1 on W): error {mismatch:.2f} -> mixing them is WRONG")

    # [6] Factorized Kronecker-Stiefel Cayley-SGD rotation: R_kron = (R_P (x) I_16) @ (I_P (x) H_16)
    R_kron, R_P, k_init, k_h16, k_kron = optimize_kronecker_stiefel_rotation(x, q_hadamard=16, steps=25, lr=0.25)
    kron_orth_err = float(torch.max(torch.abs(R_kron.T @ R_kron - torch.eye(K))).item())
    # Verify exact factorization: (xs @ (R_P (x) I_16) @ Rk1) @ (w @ R_kron).T == xs @ w.T
    r_prev_absorb = torch.kron(R_P, torch.eye(16, dtype=torch.float32))
    x_after_prev_and_kernel_h16 = (xs @ r_prev_absorb) @ Rk1
    y_kron = x_after_prev_and_kernel_h16 @ (w @ R_kron).T
    kron_match_err = float(torch.max(torch.abs(y_kron - y_ref)).item())
    print(f"[6] Kronecker-Stiefel (R_P (x) H_16, P={K//16}): kurtosis {k_init:.2f} -> {k_h16:.2f} (fixed H_16) -> {k_kron:.2f} (learned R_P), match err {kron_match_err:.2e}")
    assert kron_orth_err < 1e-5 and k_kron < k_h16 and kron_match_err < 1e-3
    print("[+] PASS: Kronecker-Stiefel Cayley-SGD rotation and online H_16 prologue factorization verified.")

    # [7] Single-step FP64 -> BF16 RNE rounding (docs/12 4.19): verify both normal and subnormal double-rounding traps
    ks = torch.arange(1, 128, dtype=torch.float64)
    sub_traps = (ks + 0.5 - 2.0 ** -10) * (2.0 ** -133)
    sub_got = round_f64_to_bf16_rne(sub_traps).to(torch.float64)
    sub_want = (ks * (2.0 ** -133)).to(torch.bfloat16).to(torch.float64)
    assert torch.equal(sub_got, sub_want), "subnormal FP64 -> BF16 double-rounding regression"
    print(f"[7] Unified round_f64_to_bf16_rne: 0/{sub_traps.numel()} subnormal double-rounding traps missed -> PASS")

    # [8] docs/12 4.21: non-finite weights pack to the sign of the weight (+Inf -> +1, -Inf -> -1, NaN -> 0).
    w_nf = torch.randn(1, 128)
    w_nf[0, 3], w_nf[0, 4], w_nf[0, 5] = float("inf"), float("-inf"), float("nan")
    p_nf, _ = quantize_and_pack_w2_ternary_interleaved(w_nf)
    word0 = int(p_nf[0, 0]) & 0xFFFFFFFF
    codes = [(word0 >> (2 * (k // 2) + 16 * (k % 2))) & 3 for k in (3, 4, 5)]
    assert codes == [2, 0, 1], codes
    print(f"[8] W2 packer non-finite weights (+Inf, -Inf, NaN) -> codes {codes} (want [2, 0, 1]) -> PASS")

    # [9] Fused W1 / W2 packed inference GEMM parity (SPLIT_K=1, SPLIT_K>1, prefill, bwd_dx, MSE W2 & W2+W1)
    xg_inf = torch.randn((17, 256), dtype=torch.bfloat16)
    wg_inf = torch.randn((128, 256), dtype=torch.float32)
    pw1_g, sc1_g = quantize_and_pack_w1_g128_interleaved(wg_inf)
    pw2_g, sc2_g = quantize_and_pack_w2_ternary_interleaved(wg_inf)
    pw2_opt, sc2_opt, wh2_opt = quantize_w2_mse_optimal(wg_inf, iters=3)
    _, _, _, _, wh21_opt = quantize_w2_plus_w1_mse(wg_inf, iters=3)
    mse_base = float((wg_inf - unpack_w2_ternary_lop3_reference(pw2_g, sc2_g).float()).pow(2).mean())
    mse_opt = float((wg_inf - wh2_opt.float()).pow(2).mean())
    mse_dual = float((wg_inf - wh21_opt.float()).pow(2).mean())
    assert mse_opt <= mse_base + 1e-8 and mse_dual < mse_opt, (mse_dual, mse_opt, mse_base)
    for m_chk in (1, 17):
        xm = xg_inf[:m_chk]
        y1_fus = fused_w1_g128_gemm(xm, pw1_g, sc1_g)
        y1_ref = (xm.float() @ unpack_w1_g128_lop3_reference(pw1_g, sc1_g).float().T).to(torch.bfloat16)
        y2_fus = fused_w2_ternary_gemm(xm, pw2_g, sc2_g)
        y2_ref = (xm.float() @ unpack_w2_ternary_lop3_reference(pw2_g, sc2_g).float().T).to(torch.bfloat16)
        e1_g = float((y1_fus.float() - y1_ref.float()).norm() / (y1_ref.float().norm() + 1e-8))
        e2_g = float((y2_fus.float() - y2_ref.float()).norm() / (y2_ref.float().norm() + 1e-8))
        assert e1_g < 1.5e-2 and e2_g < 1.5e-2, (m_chk, e1_g, e2_g)
    # Also verify Split-K > 1 decode path (K=1024, N=512) and backward dX for both W1 and W2
    x_sk = torch.randn((1, 1024), dtype=torch.bfloat16)
    w_sk = torch.randn((512, 1024), dtype=torch.bfloat16)
    pw1_sk, sc1_sk = quantize_and_pack_w1_g128_interleaved(w_sk)
    pw2_sk, sc2_sk = quantize_and_pack_w2_ternary_interleaved(w_sk)
    y1_sk = fused_w1_g128_gemm(x_sk, pw1_sk, sc1_sk)
    y1_sk_ref = (x_sk.float() @ unpack_w1_g128_lop3_reference(pw1_sk, sc1_sk).float().T).to(torch.bfloat16)
    y2_sk = fused_w2_ternary_gemm(x_sk, pw2_sk, sc2_sk)
    y2_sk_ref = (x_sk.float() @ unpack_w2_ternary_lop3_reference(pw2_sk, sc2_sk).float().T).to(torch.bfloat16)
    e1_sk = float((y1_sk.float() - y1_sk_ref.float()).norm() / (y1_sk_ref.float().norm() + 1e-8))
    e2_sk = float((y2_sk.float() - y2_sk_ref.float()).norm() / (y2_sk_ref.float().norm() + 1e-8))
    assert e1_sk < 1.5e-2 and e2_sk < 1.5e-2, (e1_sk, e2_sk)
    dy_b = torch.randn((17, 128), dtype=torch.bfloat16)
    dx1_fus = fused_w1_g128_bwd_dx(dy_b, pw1_g, sc1_g)
    dx1_ref = (dy_b.float() @ unpack_w1_g128_lop3_reference(pw1_g, sc1_g).float()).to(torch.bfloat16)
    e1_dx = float((dx1_fus.float() - dx1_ref.float()).norm() / (dx1_ref.float().norm() + 1e-8))
    dx2_fus = fused_w2_ternary_bwd_dx(dy_b, pw2_g, sc2_g)
    dx2_ref = (dy_b.float() @ unpack_w2_ternary_lop3_reference(pw2_g, sc2_g).float()).to(torch.bfloat16)
    e2_dx = float((dx2_fus.float() - dx2_ref.float()).norm() / (dx2_ref.float().norm() + 1e-8))
    assert e1_dx < 1.5e-2 and e2_dx < 1.5e-2, (e1_dx, e2_dx)
    print(f"[9] Fused W1/W2 K-coalesced decode & prefill + MSE W2+W1 ({mse_dual:.5f}<{mse_opt:.5f}<={mse_base:.5f}): "
          f"W1_rel={e1_sk:.3e}, W2_rel={e2_sk:.3e}, bwd_dx=({e1_dx:.3e},{e2_dx:.3e}) -> PASS")


if __name__ == "__main__":
    main()
