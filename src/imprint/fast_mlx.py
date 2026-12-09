"""Apple Silicon MLX acceleration primitives for Imprint training and distillation.

Includes:
1. Zero-checkpoint exact Metal forward + backward kernels for `GatedDeltaNet` (`Dk=128, Dv=128`),
   avoiding `mlx_lm`'s sequential Python loop (`gated_delta_ops`) during training.
   Uses three packed 8-rows/cols-per-SIMD-group register kernels plus the exact scalar identity
   `d(log_g_t) = reverse_cumsum(dy_t . y_t - dv_t . v_t)` (zero division by `g_t`, O(1) state memory).
2. Analytical-VJP `fast_topk_kl_divergence` eliminating the fp32 `log_softmax` backward activation
   over 248K-token vocabularies.
3. Length-sorted padded batching helpers for Qwen3.5/3.6 frozen-prefix and suffix-tail passes.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import mlx.core as mx
import mlx.nn as nn

__all__ = [
    "fast_gated_delta_context",
    "fast_gated_delta_update",
    "fast_topk_kl_divergence",
    "forward_qwen35_prefix_batched",
    "forward_qwen35_tail_logits_batched",
    "make_padded_causal_masks",
]


def _make_gdn_fwd_save_delta_kernel() -> Any:
    if not mx.metal.is_available():
        return None
    source = r"""
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

        auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
        auto y_ = y + (b_idx * T * Hv + hv_idx) * Dv;
        auto d_ = delta_out + (b_idx * T * Hv + hv_idx) * Dv;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

        float state[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          state[i] = static_cast<float>(i_state[i]);
        }

        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float gt = static_cast<float>(g_[hv_idx]);
          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] * gt;
              acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
          }
          float kv_mem =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);

          float delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);

          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] + static_cast<float>(k_[e]) * delta;
              acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
          }
          float out =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          out += simd_shuffle_xor(out, 1);
          out += simd_shuffle_xor(out, 2);
          if (lane_in_row == 0) {
            y_[dv_idx] = static_cast<InT>(out);
            d_[dv_idx] = delta;
          }

          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y_ += Hv * Dv;
          d_ += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }

        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = state[i];
        }
    """
    return mx.fast.metal_kernel(
        name="imprint_gdn_fwd_save_delta",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out", "delta_out"],
        source=source,
    )


def _make_gdn_bwd_dv_kernel() -> Any:
    if not mx.metal.is_available():
        return None
    source = r"""
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

        auto q_ = q + ((b_idx * T + (T - 1)) * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto k_ = k + ((b_idx * T + (T - 1)) * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto dy_ = dy + ((b_idx * T + (T - 1)) * Hv + hv_idx) * Dv;
        auto dv_ = dv_out + ((b_idx * T + (T - 1)) * Hv + hv_idx) * Dv;
        auto dd_ = d_delta_out + ((b_idx * T + (T - 1)) * Hv + hv_idx) * Dv;
        auto g_ = g + (b_idx * T + (T - 1)) * Hv;
        auto beta_ = beta + (b_idx * T + (T - 1)) * Hv;

        float dS[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          dS[i] = 0.0f;
        }

        for (int t = T - 1; t >= 0; --t) {
          float dy_val = static_cast<float>(dy_[dv_idx]);
          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              dS[e] = dS[e] + dy_val * static_cast<float>(q_[e]);
              acc += dS[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
          }
          float d_delta =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          d_delta += simd_shuffle_xor(d_delta, 1);
          d_delta += simd_shuffle_xor(d_delta, 2);

          float dv_val = d_delta * static_cast<float>(beta_[hv_idx]);
          float gt = static_cast<float>(g_[hv_idx]);
          if (lane_in_row == 0) {
            dv_[dv_idx] = static_cast<InT>(dv_val);
            dd_[dv_idx] = d_delta;
          }

          for (int i = 0; i < values_per_lane; ++i) {
            dS[i] = (dS[i] - dv_val * static_cast<float>(k_[i])) * gt;
          }

          q_ -= Hk * Dk;
          k_ -= Hk * Dk;
          dy_ -= Hv * Dv;
          dv_ -= Hv * Dv;
          dd_ -= Hv * Dv;
          g_ -= Hv;
          beta_ -= Hv;
        }
    """
    return mx.fast.metal_kernel(
        name="imprint_gdn_bwd_dv",
        input_names=["q", "k", "g", "beta", "dy", "T"],
        output_names=["dv_out", "d_delta_out"],
        source=source,
    )


def _make_gdn_bwd_dk1_kernel() -> Any:
    if not mx.metal.is_available():
        return None
    source = r"""
        constexpr int lanes_per_col = 4;
        constexpr int cols_per_simdgroup = 32 / lanes_per_col;
        constexpr int values_per_lane = Dv / lanes_per_col;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto col_in_simdgroup = lane / lanes_per_col;
        auto lane_in_col = lane & (lanes_per_col - 1);
        auto col_group = thread_position_in_grid.y;
        auto dk_idx = col_group * cols_per_simdgroup + col_in_simdgroup;

        auto q_ = q + ((b_idx * T + (T - 1)) * Hk + hk_idx) * Dk;
        auto k_ = k + ((b_idx * T + (T - 1)) * Hk + hk_idx) * Dk;
        auto dy_ = dy + ((b_idx * T + (T - 1)) * Hv + hv_idx) * Dv + lane_in_col * values_per_lane;
        auto dv_ = dv_in + ((b_idx * T + (T - 1)) * Hv + hv_idx) * Dv + lane_in_col * values_per_lane;
        auto delta_ = delta_in + ((b_idx * T + (T - 1)) * Hv + hv_idx) * Dv + lane_in_col * values_per_lane;
        auto dk1_ = dk1_out + ((b_idx * T + (T - 1)) * Hv + hv_idx) * Dk;
        auto g_ = g + (b_idx * T + (T - 1)) * Hv;

        float dS[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          dS[i] = 0.0f;
        }

        for (int t = T - 1; t >= 0; --t) {
          float q_val = static_cast<float>(q_[dk_idx]);
          float k_val = static_cast<float>(k_[dk_idx]);
          float gt = static_cast<float>(g_[hv_idx]);

          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              dS[e] = dS[e] + static_cast<float>(dy_[e]) * q_val;
              acc += dS[e] * static_cast<float>(delta_[e]);
              dS[e] = (dS[e] - static_cast<float>(dv_[e]) * k_val) * gt;
            }
            part[pb] = acc;
          }
          float dk1_val =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          dk1_val += simd_shuffle_xor(dk1_val, 1);
          dk1_val += simd_shuffle_xor(dk1_val, 2);

          if (lane_in_col == 0) {
            dk1_[dk_idx] = dk1_val;
          }

          q_ -= Hk * Dk;
          k_ -= Hk * Dk;
          dy_ -= Hv * Dv;
          dv_ -= Hv * Dv;
          delta_ -= Hv * Dv;
          dk1_ -= Hv * Dk;
          g_ -= Hv;
        }
    """
    return mx.fast.metal_kernel(
        name="imprint_gdn_bwd_dk1",
        input_names=["q", "k", "g", "dy", "dv_in", "delta_in", "T"],
        output_names=["dk1_out"],
        source=source,
    )


def _make_gdn_bwd_dq_dk_kernel() -> Any:
    if not mx.metal.is_available():
        return None
    source = r"""
        constexpr int lanes_per_col = 4;
        constexpr int cols_per_simdgroup = 32 / lanes_per_col;
        constexpr int values_per_lane = Dv / lanes_per_col;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto col_in_simdgroup = lane / lanes_per_col;
        auto lane_in_col = lane & (lanes_per_col - 1);
        auto col_group = thread_position_in_grid.y;
        auto dk_idx = col_group * cols_per_simdgroup + col_in_simdgroup;

        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk;
        auto dy_ = dy + (b_idx * T * Hv + hv_idx) * Dv + lane_in_col * values_per_lane;
        auto dv_ = dv_in + (b_idx * T * Hv + hv_idx) * Dv + lane_in_col * values_per_lane;
        auto delta_ = delta_in + (b_idx * T * Hv + hv_idx) * Dv + lane_in_col * values_per_lane;
        auto dk1_ = dk1_in + (b_idx * T * Hv + hv_idx) * Dk;
        auto dq_ = dq_out + (b_idx * T * Hv + hv_idx) * Dk;
        auto dk_ = dk_out + (b_idx * T * Hv + hv_idx) * Dk;
        auto g_ = g + b_idx * T * Hv;

        auto i_state = state_in + (n * Dv + lane_in_col * values_per_lane) * Dk + dk_idx;
        float S[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          S[i] = static_cast<float>(i_state[i * Dk]);
        }

        for (int t = 0; t < T; ++t) {
          float k_val = static_cast<float>(k_[dk_idx]);
          float gt = static_cast<float>(g_[hv_idx]);

          float part_k2[partials_per_lane];
          float part_q[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc_k2 = 0.0f;
            float acc_q = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              float s_tilde = S[e] * gt;
              acc_k2 -= s_tilde * static_cast<float>(dv_[e]);
              float s_new = s_tilde + static_cast<float>(delta_[e]) * k_val;
              S[e] = s_new;
              acc_q += s_new * static_cast<float>(dy_[e]);
            }
            part_k2[pb] = acc_k2;
            part_q[pb] = acc_q;
          }
          float dk2_val =
              ((part_k2[0] + part_k2[1]) + (part_k2[2] + part_k2[3])) +
              ((part_k2[4] + part_k2[5]) + (part_k2[6] + part_k2[7]));
          dk2_val += simd_shuffle_xor(dk2_val, 1);
          dk2_val += simd_shuffle_xor(dk2_val, 2);

          float dq_val =
              ((part_q[0] + part_q[1]) + (part_q[2] + part_q[3])) +
              ((part_q[4] + part_q[5]) + (part_q[6] + part_q[7]));
          dq_val += simd_shuffle_xor(dq_val, 1);
          dq_val += simd_shuffle_xor(dq_val, 2);

          if (lane_in_col == 0) {
            dq_[dk_idx] = static_cast<InT>(dq_val);
            dk_[dk_idx] = static_cast<InT>(dk1_[dk_idx] + dk2_val);
          }

          k_ += Hk * Dk;
          dy_ += Hv * Dv;
          dv_ += Hv * Dv;
          delta_ += Hv * Dv;
          dk1_ += Hv * Dk;
          dq_ += Hv * Dk;
          dk_ += Hv * Dk;
          g_ += Hv;
        }
    """
    return mx.fast.metal_kernel(
        name="imprint_gdn_bwd_dq_dk",
        input_names=["k", "g", "dy", "dv_in", "delta_in", "dk1_in", "state_in", "T"],
        output_names=["dq_out", "dk_out"],
        source=source,
    )


_K_GDN_FWD = _make_gdn_fwd_save_delta_kernel()
_K_GDN_BWD_DV = _make_gdn_bwd_dv_kernel()
_K_GDN_BWD_DK1 = _make_gdn_bwd_dk1_kernel()
_K_GDN_BWD_DQDK = _make_gdn_bwd_dq_dk_kernel()


@mx.compile
def _compute_log_g_and_beta(A_log: mx.array, a: mx.array, dt_bias: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
    log_g = -mx.exp(A_log.astype(mx.float32)) * nn.softplus(
        a.astype(mx.float32) + dt_bias.astype(mx.float32)
    )
    beta = mx.sigmoid(b.astype(mx.float32))
    return log_g, beta


@mx.compile
def _gdn_post_vjp(
    dy: mx.array,
    y: mx.array,
    dv: mx.array,
    v: mx.array,
    delta: mx.array,
    d_delta: mx.array,
    beta: mx.array,
) -> tuple[mx.array, mx.array]:
    dbeta = mx.sum(delta * d_delta, axis=-1) / mx.maximum(beta, 1e-8)
    term = mx.sum(
        dy.astype(mx.float32) * y.astype(mx.float32)
        - dv.astype(mx.float32) * v.astype(mx.float32),
        axis=-1,
    )
    d_log_g = mx.cumsum(term[:, ::-1, :], axis=1)[:, ::-1, :]
    return d_log_g, dbeta


@mx.custom_function
def _gdn_metal_3k(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_g: mx.array,
    beta: mx.array,
    state_in: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    g = mx.exp(log_g)
    y, state_out, delta = _K_GDN_FWD(
        inputs=[q, k, v, g, beta, state_in, T],
        template=[("InT", q.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(32, Dv // 8, B * Hv),
        threadgroup=(32, 2, 1),
        output_shapes=[(B, T, Hv, Dv), state_in.shape, (B, T, Hv, Dv)],
        output_dtypes=[q.dtype, mx.float32, mx.float32],
    )
    return y, state_out, delta


@_gdn_metal_3k.vjp
def _gdn_metal_3k_vjp(
    primals: tuple[mx.array, ...],
    cotangents: tuple[mx.array, ...],
    outputs: tuple[mx.array, ...],
) -> tuple[mx.array, ...]:
    q, k, v, log_g, beta, state_in = primals
    dy, _, _ = cotangents
    y, _, delta = outputs
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    g = mx.exp(log_g)
    tmpl = [("InT", q.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)]

    dv, d_delta = _K_GDN_BWD_DV(
        inputs=[q, k, g, beta, dy, T],
        template=tmpl,
        grid=(32, Dv // 8, B * Hv),
        threadgroup=(32, 2, 1),
        output_shapes=[(B, T, Hv, Dv), (B, T, Hv, Dv)],
        output_dtypes=[q.dtype, mx.float32],
    )
    dk1 = _K_GDN_BWD_DK1(
        inputs=[q, k, g, dy, dv, delta, T],
        template=tmpl,
        grid=(32, Dk // 8, B * Hv),
        threadgroup=(32, 2, 1),
        output_shapes=[(B, T, Hv, Dk)],
        output_dtypes=[mx.float32],
    )[0]
    dq_hv, dk_hv = _K_GDN_BWD_DQDK(
        inputs=[k, g, dy, dv, delta, dk1, state_in, T],
        template=tmpl,
        grid=(32, Dk // 8, B * Hv),
        threadgroup=(32, 2, 1),
        output_shapes=[(B, T, Hv, Dk), (B, T, Hv, Dk)],
        output_dtypes=[q.dtype, q.dtype],
    )
    if (rep := Hv // Hk) > 1:
        dq = dq_hv.reshape(B, T, Hk, rep, Dk).sum(axis=3)
        dk = dk_hv.reshape(B, T, Hk, rep, Dk).sum(axis=3)
    else:
        dq, dk = dq_hv, dk_hv
    d_log_g, dbeta = _gdn_post_vjp(dy, y, dv, v, delta, d_delta, beta)
    return dq, dk, dv, d_log_g, dbeta, mx.zeros_like(state_in)


def fast_gated_delta_update(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
    *,
    use_kernel: bool = True,
    lower_bound: float | None = None,
    allow_neg_eigval: bool = False,
    _fallback: Any = None,
) -> tuple[mx.array, mx.array]:
    """Differentiable Metal GatedDeltaNet update (falls back to `mlx_lm` outside Dk=Dv=128 Metal training)."""
    if (
        use_kernel
        or lower_bound is not None
        or allow_neg_eigval
        or _K_GDN_FWD is None
        or mx.default_device() != mx.gpu
        or k.shape[1] == 0
        or a.ndim != 3
        or k.shape[-1] != 128
        or v.shape[-1] != 128
        or v.shape[2] < k.shape[2]
        or (v.shape[2] % k.shape[2] != 0)
    ):
        if _fallback is None:
            from mlx_lm.models.gated_delta import gated_delta_update as _fallback
        return _fallback(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            state,
            mask,
            use_kernel=use_kernel,
            lower_bound=lower_bound,
            allow_neg_eigval=allow_neg_eigval,
        )

    B, _, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    log_g, beta = _compute_log_g_and_beta(A_log, a, dt_bias, b)
    if mask is not None:
        m = mask[..., None]
        log_g = mx.where(m, log_g, 0.0)
        beta = mx.where(m, beta, 0.0)
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    elif state.dtype != mx.float32:
        state = state.astype(mx.float32)
    y, state_out, _ = _gdn_metal_3k(q, k, v, log_g, beta, state)
    if mask is not None:
        y = mx.where(mask[..., None, None], y, 0.0)
    return y, state_out


@contextlib.contextmanager
def fast_gated_delta_context() -> Iterator[None]:
    """Temporarily wire the zero-checkpoint Metal backward GatedDeltaNet into `mlx_lm` Qwen3.5/Next."""
    if _K_GDN_FWD is None or mx.default_device() != mx.gpu:
        yield
        return

    patched: list[tuple[Any, Any]] = []
    for mod_name in ("mlx_lm.models.qwen3_5", "mlx_lm.models.qwen3_next"):
        try:
            mod = __import__(mod_name, fromlist=["gated_delta_update"])
        except Exception:
            continue
        orig = getattr(mod, "gated_delta_update", None)
        if orig is None:
            continue

        def _wrapped(
            q: mx.array,
            k: mx.array,
            v: mx.array,
            a: mx.array,
            b: mx.array,
            A_log: mx.array,
            dt_bias: mx.array,
            state: mx.array | None = None,
            mask: mx.array | None = None,
            *,
            use_kernel: bool = True,
            lower_bound: float | None = None,
            allow_neg_eigval: bool = False,
            _orig: Any = orig,
        ) -> tuple[mx.array, mx.array]:
            return fast_gated_delta_update(
                q,
                k,
                v,
                a,
                b,
                A_log,
                dt_bias,
                state,
                mask,
                use_kernel=use_kernel,
                lower_bound=lower_bound,
                allow_neg_eigval=allow_neg_eigval,
                _fallback=_orig,
            )

        mod.gated_delta_update = _wrapped
        patched.append((mod, orig))
    try:
        yield
    finally:
        for mod, orig in patched:
            mod.gated_delta_update = orig


# --- Analytical-VJP Top-K KL Divergence (saves ~318 MB & avoids fp32 log_softmax bwd graph) ---


@mx.compile
def _topk_kl_fwd_compiled(
    logits: mx.array, t_idx: mx.array, t_pk: mx.array, t_lpk: mx.array
) -> tuple[mx.array, mx.array, mx.array]:
    l32 = logits.astype(mx.float32)
    lse = mx.logsumexp(l32, axis=-1, keepdims=True)
    s_lp_k = mx.take_along_axis(l32, t_idx, axis=-1) - lse
    kl_head = mx.sum(t_pk * (t_lpk - s_lp_k), axis=-1)
    t_rem = mx.maximum(1.0 - mx.sum(t_pk, axis=-1), 0.0)
    s_rem = mx.clip(1.0 - mx.sum(mx.exp(s_lp_k), axis=-1), 1e-7, 1.0)
    kl_tail = mx.where(t_rem > 1e-7, t_rem * (mx.log(mx.maximum(t_rem, 1e-7)) - mx.log(s_rem)), 0.0)
    per_tok = kl_head + kl_tail
    return mx.mean(mx.maximum(per_tok, 0.0)), lse, (per_tok > 0.0).astype(mx.float32)


@mx.compile
def _topk_kl_bwd_compiled(
    logits: mx.array,
    t_idx: mx.array,
    t_pk: mx.array,
    lse: mx.array,
    active: mx.array,
    cotangent: mx.array,
) -> mx.array:
    l32 = logits.astype(mx.float32)
    probs = mx.exp(l32 - lse)
    p_k = mx.take_along_axis(probs, t_idx, axis=-1)
    t_sum = mx.sum(t_pk, axis=-1, keepdims=True)
    t_rem = mx.maximum(1.0 - t_sum, 0.0)
    s_rem_raw = 1.0 - mx.sum(p_k, axis=-1, keepdims=True)
    s_rem = mx.clip(s_rem_raw, 1e-7, 1.0)
    tail_active = (t_rem > 1e-7) & (s_rem_raw > 1e-7)
    coeff_out = mx.where(tail_active, 1.0 - t_rem / s_rem, t_sum)
    coeff_in = mx.where(tail_active, 1.0, t_sum)
    dz = probs * coeff_out
    dz = mx.put_along_axis(dz, t_idx, p_k * coeff_in - t_pk, axis=-1)
    n_tok = float(max(logits.shape[0] * logits.shape[1], 1))
    return (dz * (cotangent.astype(mx.float32) / n_tok) * active[..., None]).astype(logits.dtype)


@mx.custom_function
def _topk_kl_custom(
    logits: mx.array, t_idx: mx.array, t_pk: mx.array, t_lpk: mx.array
) -> tuple[mx.array, mx.array, mx.array]:
    return _topk_kl_fwd_compiled(logits, t_idx, t_pk, t_lpk)


@_topk_kl_custom.vjp
def _topk_kl_custom_vjp(
    primals: tuple[mx.array, ...],
    cotangents: tuple[mx.array, ...],
    outputs: tuple[mx.array, ...],
) -> tuple[mx.array, ...]:
    logits, t_idx, t_pk, _ = primals
    cot_kl, _, _ = cotangents
    _, lse, active = outputs
    d_logits = _topk_kl_bwd_compiled(logits, t_idx, t_pk, lse, active, cot_kl)
    return d_logits, mx.zeros_like(t_idx), mx.zeros_like(t_pk), mx.zeros_like(t_pk)


def fast_topk_kl_divergence(
    student_logits: mx.array,
    t_idx: mx.array,
    t_probs: mx.array,
    t_log_probs: mx.array,
) -> mx.array:
    """Exact forward KL(teacher || student) over top-k + tail with analytical low-memory VJP."""
    kl, _, _ = _topk_kl_custom(student_logits, t_idx, t_probs, t_log_probs)
    return kl


# --- Length-sorted padded batching helpers for Qwen3.5/3.6 ---


def make_padded_causal_masks(
    lengths: list[int], max_len: int, dtype: mx.Dtype
) -> tuple[mx.array, mx.array]:
    """Build `(fa_mask [B, 1, T, T] additive, ssm_mask [B, T] bool)` for padded Qwen3.5 batches."""
    pos = mx.arange(max_len)
    valid = pos[None, :] < mx.array(lengths)[:, None]
    causal = pos[:, None] >= pos[None, :]
    allowed = (causal[None, :, :] & valid[:, None, :]) | mx.eye(max_len, dtype=mx.bool_)[None, :, :]
    fa_mask = mx.where(
        allowed[:, None, :, :],
        mx.array(0.0, dtype=dtype),
        mx.array(-1e9, dtype=dtype),
    )
    return fa_mask, valid


def forward_qwen35_prefix_batched(
    model: Any,
    seqs: list[list[int]],
    start_idx: int,
    *,
    batch_size: int = 16,
) -> list[mx.array]:
    """Run embed + frozen prefix layers `[:start_idx]` in length-sorted padded batches."""
    if not seqs:
        return []
    from imprint.portal_mlx import get_model_layers

    inner = model.language_model.model
    layers = get_model_layers(model)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out: list[mx.array | None] = [None] * len(seqs)
    for s in range(0, len(order), batch_size):
        idxs = order[s : s + batch_size]
        lens = [len(seqs[i]) for i in idxs]
        mlen = max(lens)
        pad_ids = mx.array([seqs[i] + [0] * (mlen - len(seqs[i])) for i in idxs], dtype=mx.int32)
        h = inner.embed_tokens(pad_ids)
        if start_idx > 0:
            fa_m, ssm_m = make_padded_causal_masks(lens, mlen, h.dtype)
            for layer in layers[:start_idx]:
                h = layer(h, mask=ssm_m if layer.is_linear else fa_m, cache=None)
        mx.eval(h)
        for bi, oi in enumerate(idxs):
            out[oi] = h[bi : bi + 1, : lens[bi], :]
    return out  # type: ignore[return-value]


def forward_qwen35_tail_logits_batched(
    model: Any,
    h_list: list[mx.array],
    resp_starts: list[int],
    start_idx: int,
    *,
    batch_size: int = 12,
    out_dtype: mx.Dtype | None = mx.bfloat16,
) -> list[mx.array]:
    """Run suffix layers `[start_idx:]` + norm + single batched `lm_head` over response tokens."""
    if not h_list:
        return []
    from imprint.portal_mlx import get_model_layers

    lm = model.language_model
    inner = lm.model
    layers = get_model_layers(model)
    order = sorted(range(len(h_list)), key=lambda i: int(h_list[i].shape[1]))
    out: list[mx.array | None] = [None] * len(h_list)
    for s in range(0, len(order), batch_size):
        idxs = order[s : s + batch_size]
        lens = [int(h_list[i].shape[1]) for i in idxs]
        mlen = max(lens)
        rows = [
            h_list[i][0] if lens[j] == mlen else mx.pad(h_list[i][0], [(0, mlen - lens[j]), (0, 0)])
            for j, i in enumerate(idxs)
        ]
        x = mx.stack(rows, axis=0)
        fa_m, ssm_m = make_padded_causal_masks(lens, mlen, x.dtype)
        for layer in layers[start_idx:]:
            x = layer(x, mask=ssm_m if layer.is_linear else fa_m, cache=None)
        x = inner.norm(x)
        # Concatenate all response hidden vectors so lm_head executes as ONE dense matmul!
        slices = [x[j, resp_starts[oi] - 1 : lens[j] - 1, :] for j, oi in enumerate(idxs)]
        counts = [int(sl.shape[0]) for sl in slices]
        if sum(counts) == 0:
            v_dim = int(lm.lm_head.weight.shape[0])
            empty_dtype = out_dtype or x.dtype
            for oi in idxs:
                out[oi] = mx.zeros((1, 0, v_dim), dtype=empty_dtype)
            continue
        stacked_logits = lm.lm_head(mx.concatenate(slices, axis=0))
        if out_dtype is not None and stacked_logits.dtype != out_dtype:
            stacked_logits = stacked_logits.astype(out_dtype)
        mx.eval(stacked_logits)
        offset = 0
        for j, oi in enumerate(idxs):
            c = counts[j]
            out[oi] = stacked_logits[offset : offset + c][None, :, :]
            offset += c
    return out  # type: ignore[return-value]
