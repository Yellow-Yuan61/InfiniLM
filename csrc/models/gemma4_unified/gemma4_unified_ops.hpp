#pragma once

// Op-level helpers shared by the gemma4_unified text, image and audio paths.
//
// Two InfiniOps gaps on MetaX C550 are bridged here instead of in
// csrc/layers or csrc/execution, so no shared framework behaviour changes:
//
//  * `Cat` has no C550 implementation. Sequence assembly writes each segment
//    into a caller-allocated buffer through `Copy` on a narrowed view.
//  * GeGLU needs `gelu_pytorch_tanh`; `Gelu(approximate="tanh")` provides it and
//    the product is a plain `Mul`, so no fused [gate, up] split is required.
//
// Both helpers keep every operand on the worker device: nothing is staged
// through the host, and no temporary beyond the activation the math needs is
// allocated.

#include "execution/submit.hpp"
#include "runtime/runtime.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4_unified {

/// Writes `src` into `dst` starting at `offset` along `dim`.
///
/// `dst` is supplied by the caller and keeps its full shape; only the
/// `[offset, offset + src.size(dim))` slab is touched, so callers can assemble
/// a text/image/audio sequence with one `copy_into` per segment. `src` and
/// `dst` must agree on rank, dtype, device and every dimension other than
/// `dim`.
inline void copy_into(infinilm::runtime::Runtime &runtime,
                      const infinilm::runtime::Tensor &dst,
                      const infinilm::runtime::Tensor &src,
                      size_t offset,
                      size_t dim) {
    runtime.assertOwnerThread();
    if (!dst || !src) {
        throw std::invalid_argument("gemma4_unified copy_into requires allocated tensors");
    }
    if (dst->device() != runtime.device() || src->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified copy_into requires tensors on the worker device");
    }
    const size_t ndim = dst->ndim();
    if (ndim == 0 || src->ndim() != ndim) {
        throw std::invalid_argument("gemma4_unified copy_into requires equal, non-scalar ranks");
    }
    if (dim >= ndim) {
        throw std::out_of_range("gemma4_unified copy_into dim is out of range");
    }
    if (dst->dtype() != src->dtype()) {
        throw std::invalid_argument("gemma4_unified copy_into requires matching dtypes");
    }
    for (size_t axis = 0; axis < ndim; ++axis) {
        if (axis != dim && src->size(axis) != dst->size(axis)) {
            throw std::invalid_argument("gemma4_unified copy_into requires matching non-copied dimensions");
        }
    }
    const size_t length = src->size(dim);
    if (offset > dst->size(dim) || length > dst->size(dim) - offset) {
        throw std::out_of_range("gemma4_unified copy_into writes past the destination bound");
    }
    if (length == 0) {
        return;
    }
    const auto destination = dst->narrow({{dim, offset, length}});
    execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
        src, false, destination);
    INFINILM_TRACE_OP(Copy, destination);
}

/// Computes `dst = gelu(gate) * up`, elementwise, in place into `dst`.
///
/// The default matches Gemma's `gelu_pytorch_tanh`. All three tensors must
/// share a shape, dtype and device; `dst` must not alias `gate` or `up`.
inline void geglu_into(infinilm::runtime::Runtime &runtime,
                       const infinilm::runtime::Tensor &dst,
                       const infinilm::runtime::Tensor &gate,
                       const infinilm::runtime::Tensor &up,
                       bool tanh_approximation = true) {
    runtime.assertOwnerThread();
    if (!dst || !gate || !up) {
        throw std::invalid_argument("gemma4_unified geglu_into requires allocated tensors");
    }
    if (dst->device() != runtime.device()
        || gate->device() != runtime.device()
        || up->device() != runtime.device()) {
        throw std::invalid_argument("gemma4_unified geglu_into requires tensors on the worker device");
    }
    if (dst->shape() != gate->shape() || dst->shape() != up->shape()) {
        throw std::invalid_argument("gemma4_unified geglu_into requires identical shapes");
    }
    if (dst->dtype() != gate->dtype() || dst->dtype() != up->dtype()) {
        throw std::invalid_argument("gemma4_unified geglu_into requires identical dtypes");
    }
    if (dst->ndim() == 0) {
        throw std::invalid_argument("gemma4_unified geglu_into requires a non-scalar tensor");
    }
    if (dst->numel() == 0) {
        return;
    }
    const auto device_type = runtime.device().type();
    auto activated = infinilm::runtime::Tensor::empty(runtime, gate->shape(), gate->dtype());
    execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Gelu::DefaultConfig(device_type),
        gate, std::string{tanh_approximation ? "tanh" : "none"}, activated);
    execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(device_type),
        activated, up, dst);
    INFINILM_TRACE_OP(GeGLU, dst);
}

} // namespace infinilm::models::gemma4_unified
