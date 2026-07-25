"""Fused EML expression-forest MSE and parameter-gradient kernels."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


LEAF_VARIABLE = 0
LEAF_ONE = 1
LEAF_PARAMETER = 2
MAX_DEPTH = 5
MAX_LEAVES = 1 << MAX_DEPTH
MAX_PARAMETER_SLOTS = 32
DEFAULT_BLOCK_N = 128


@triton.jit
def _finite_mask(value, max_abs: tl.constexpr):
    return (value == value) & (tl.abs(value) < max_abs)


@triton.jit
def _eml_node(left, right, left_valid, right_valid, left_domain, right_domain, left_overflow, right_overflow, alpha: tl.constexpr, max_abs: tl.constexpr):
    domain_bad = left_domain | right_domain | (left_valid & right_valid & (right <= 0.0))
    raw = tl.exp(alpha * left) - tl.log(right)
    finite = _finite_mask(raw, max_abs)
    overflow_bad = left_overflow | right_overflow | (left_valid & right_valid & (right > 0.0) & (~finite))
    valid = left_valid & right_valid & (right > 0.0) & finite
    value = tl.where(valid, raw, 0.0)
    return value, valid, domain_bad, overflow_bad


@triton.jit
def _left_grad(cotangent, left, alpha: tl.constexpr):
    return cotangent * alpha * tl.exp(alpha * left)


@triton.jit
def _right_grad(cotangent, right):
    return -cotangent / right


@triton.jit
def _load_leaf(
    X,
    leaf_types,
    leaf_indices,
    parameters,
    program_id,
    offsets,
    sample_mask,
    variables: tl.constexpr,
    parameter_slots: tl.constexpr,
    leaf_count: tl.constexpr,
    x_stride0: tl.constexpr,
    x_stride1: tl.constexpr,
    type_stride0: tl.constexpr,
    type_stride1: tl.constexpr,
    index_stride0: tl.constexpr,
    index_stride1: tl.constexpr,
    param_stride0: tl.constexpr,
    param_stride1: tl.constexpr,
    leaf: tl.constexpr,
    max_abs: tl.constexpr,
):
    zero = offsets * 0.0
    one = zero + 1.0
    if leaf < leaf_count:
        leaf_type = tl.load(leaf_types + program_id * type_stride0 + leaf * type_stride1)
        leaf_index = tl.load(leaf_indices + program_id * index_stride0 + leaf * index_stride1)
        variable_ok = (leaf_type != 0) | ((leaf_index >= 0) & (leaf_index < variables))
        parameter_ok = (leaf_type != 2) | ((leaf_index >= 0) & (leaf_index < parameter_slots))
        known_type = (leaf_type == 0) | (leaf_type == 1) | (leaf_type == 2)

        variable_value = tl.load(
            X + offsets * x_stride0 + leaf_index * x_stride1,
            mask=sample_mask & (leaf_type == 0) & variable_ok,
            other=0.0,
        )
        parameter_value = tl.load(
            parameters + program_id * param_stride0 + leaf_index * param_stride1,
            mask=(leaf_type == 2) & parameter_ok,
            other=0.0,
        )
        value = tl.where(leaf_type == 0, variable_value, tl.where(leaf_type == 1, one, parameter_value))
        finite = _finite_mask(value, max_abs)
        valid = sample_mask & known_type & variable_ok & parameter_ok & finite
        overflow = sample_mask & known_type & variable_ok & parameter_ok & (~finite)
        return tl.where(valid, value, 0.0), valid, sample_mask & False, overflow
    return zero, sample_mask & False, sample_mask & False, sample_mask & False


@triton.jit
def _fused_eml_mse_grad_partials_kernel(
    X,
    target,
    leaf_types,
    leaf_indices,
    parameters,
    partial_loss,
    partial_grad,
    partial_invalid,
    partial_domain,
    partial_overflow,
    samples: tl.constexpr,
    variables: tl.constexpr,
    parameter_slots: tl.constexpr,
    leaf_count: tl.constexpr,
    tiles: tl.constexpr,
    x_stride0: tl.constexpr,
    x_stride1: tl.constexpr,
    type_stride0: tl.constexpr,
    type_stride1: tl.constexpr,
    index_stride0: tl.constexpr,
    index_stride1: tl.constexpr,
    param_stride0: tl.constexpr,
    param_stride1: tl.constexpr,
    depth: tl.constexpr,
    alpha: tl.constexpr,
    max_abs: tl.constexpr,
    block_n: tl.constexpr,
):
    program_id = tl.program_id(0)
    tile_id = tl.program_id(1)
    offsets = tile_id * block_n + tl.arange(0, block_n)
    sample_mask = offsets < samples
    zero = offsets * 0.0

    l0 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 0, max_abs)
    l1 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 1, max_abs)
    l2 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 2, max_abs)
    l3 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 3, max_abs)
    l4 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 4, max_abs)
    l5 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 5, max_abs)
    l6 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 6, max_abs)
    l7 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 7, max_abs)
    l8 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 8, max_abs)
    l9 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 9, max_abs)
    l10 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 10, max_abs)
    l11 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 11, max_abs)
    l12 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 12, max_abs)
    l13 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 13, max_abs)
    l14 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 14, max_abs)
    l15 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 15, max_abs)
    l16 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 16, max_abs)
    l17 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 17, max_abs)
    l18 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 18, max_abs)
    l19 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 19, max_abs)
    l20 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 20, max_abs)
    l21 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 21, max_abs)
    l22 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 22, max_abs)
    l23 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 23, max_abs)
    l24 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 24, max_abs)
    l25 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 25, max_abs)
    l26 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 26, max_abs)
    l27 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 27, max_abs)
    l28 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 28, max_abs)
    l29 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 29, max_abs)
    l30 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 30, max_abs)
    l31 = _load_leaf(X, leaf_types, leaf_indices, parameters, program_id, offsets, sample_mask, variables, parameter_slots, leaf_count, x_stride0, x_stride1, type_stride0, type_stride1, index_stride0, index_stride1, param_stride0, param_stride1, 31, max_abs)

    values0 = (l0[0], l1[0], l2[0], l3[0], l4[0], l5[0], l6[0], l7[0], l8[0], l9[0], l10[0], l11[0], l12[0], l13[0], l14[0], l15[0], l16[0], l17[0], l18[0], l19[0], l20[0], l21[0], l22[0], l23[0], l24[0], l25[0], l26[0], l27[0], l28[0], l29[0], l30[0], l31[0])
    valid0 = (l0[1], l1[1], l2[1], l3[1], l4[1], l5[1], l6[1], l7[1], l8[1], l9[1], l10[1], l11[1], l12[1], l13[1], l14[1], l15[1], l16[1], l17[1], l18[1], l19[1], l20[1], l21[1], l22[1], l23[1], l24[1], l25[1], l26[1], l27[1], l28[1], l29[1], l30[1], l31[1])
    domain0 = (l0[2], l1[2], l2[2], l3[2], l4[2], l5[2], l6[2], l7[2], l8[2], l9[2], l10[2], l11[2], l12[2], l13[2], l14[2], l15[2], l16[2], l17[2], l18[2], l19[2], l20[2], l21[2], l22[2], l23[2], l24[2], l25[2], l26[2], l27[2], l28[2], l29[2], l30[2], l31[2])
    overflow0 = (l0[3], l1[3], l2[3], l3[3], l4[3], l5[3], l6[3], l7[3], l8[3], l9[3], l10[3], l11[3], l12[3], l13[3], l14[3], l15[3], l16[3], l17[3], l18[3], l19[3], l20[3], l21[3], l22[3], l23[3], l24[3], l25[3], l26[3], l27[3], l28[3], l29[3], l30[3], l31[3])

    level1 = (
        _eml_node(values0[0], values0[1], valid0[0], valid0[1], domain0[0], domain0[1], overflow0[0], overflow0[1], alpha, max_abs),
        _eml_node(values0[2], values0[3], valid0[2], valid0[3], domain0[2], domain0[3], overflow0[2], overflow0[3], alpha, max_abs),
        _eml_node(values0[4], values0[5], valid0[4], valid0[5], domain0[4], domain0[5], overflow0[4], overflow0[5], alpha, max_abs),
        _eml_node(values0[6], values0[7], valid0[6], valid0[7], domain0[6], domain0[7], overflow0[6], overflow0[7], alpha, max_abs),
        _eml_node(values0[8], values0[9], valid0[8], valid0[9], domain0[8], domain0[9], overflow0[8], overflow0[9], alpha, max_abs),
        _eml_node(values0[10], values0[11], valid0[10], valid0[11], domain0[10], domain0[11], overflow0[10], overflow0[11], alpha, max_abs),
        _eml_node(values0[12], values0[13], valid0[12], valid0[13], domain0[12], domain0[13], overflow0[12], overflow0[13], alpha, max_abs),
        _eml_node(values0[14], values0[15], valid0[14], valid0[15], domain0[14], domain0[15], overflow0[14], overflow0[15], alpha, max_abs),
        _eml_node(values0[16], values0[17], valid0[16], valid0[17], domain0[16], domain0[17], overflow0[16], overflow0[17], alpha, max_abs),
        _eml_node(values0[18], values0[19], valid0[18], valid0[19], domain0[18], domain0[19], overflow0[18], overflow0[19], alpha, max_abs),
        _eml_node(values0[20], values0[21], valid0[20], valid0[21], domain0[20], domain0[21], overflow0[20], overflow0[21], alpha, max_abs),
        _eml_node(values0[22], values0[23], valid0[22], valid0[23], domain0[22], domain0[23], overflow0[22], overflow0[23], alpha, max_abs),
        _eml_node(values0[24], values0[25], valid0[24], valid0[25], domain0[24], domain0[25], overflow0[24], overflow0[25], alpha, max_abs),
        _eml_node(values0[26], values0[27], valid0[26], valid0[27], domain0[26], domain0[27], overflow0[26], overflow0[27], alpha, max_abs),
        _eml_node(values0[28], values0[29], valid0[28], valid0[29], domain0[28], domain0[29], overflow0[28], overflow0[29], alpha, max_abs),
        _eml_node(values0[30], values0[31], valid0[30], valid0[31], domain0[30], domain0[31], overflow0[30], overflow0[31], alpha, max_abs),
    )
    level2 = (
        _eml_node(level1[0][0], level1[1][0], level1[0][1], level1[1][1], level1[0][2], level1[1][2], level1[0][3], level1[1][3], alpha, max_abs),
        _eml_node(level1[2][0], level1[3][0], level1[2][1], level1[3][1], level1[2][2], level1[3][2], level1[2][3], level1[3][3], alpha, max_abs),
        _eml_node(level1[4][0], level1[5][0], level1[4][1], level1[5][1], level1[4][2], level1[5][2], level1[4][3], level1[5][3], alpha, max_abs),
        _eml_node(level1[6][0], level1[7][0], level1[6][1], level1[7][1], level1[6][2], level1[7][2], level1[6][3], level1[7][3], alpha, max_abs),
        _eml_node(level1[8][0], level1[9][0], level1[8][1], level1[9][1], level1[8][2], level1[9][2], level1[8][3], level1[9][3], alpha, max_abs),
        _eml_node(level1[10][0], level1[11][0], level1[10][1], level1[11][1], level1[10][2], level1[11][2], level1[10][3], level1[11][3], alpha, max_abs),
        _eml_node(level1[12][0], level1[13][0], level1[12][1], level1[13][1], level1[12][2], level1[13][2], level1[12][3], level1[13][3], alpha, max_abs),
        _eml_node(level1[14][0], level1[15][0], level1[14][1], level1[15][1], level1[14][2], level1[15][2], level1[14][3], level1[15][3], alpha, max_abs),
    )
    level3 = (
        _eml_node(level2[0][0], level2[1][0], level2[0][1], level2[1][1], level2[0][2], level2[1][2], level2[0][3], level2[1][3], alpha, max_abs),
        _eml_node(level2[2][0], level2[3][0], level2[2][1], level2[3][1], level2[2][2], level2[3][2], level2[2][3], level2[3][3], alpha, max_abs),
        _eml_node(level2[4][0], level2[5][0], level2[4][1], level2[5][1], level2[4][2], level2[5][2], level2[4][3], level2[5][3], alpha, max_abs),
        _eml_node(level2[6][0], level2[7][0], level2[6][1], level2[7][1], level2[6][2], level2[7][2], level2[6][3], level2[7][3], alpha, max_abs),
    )
    level4 = (
        _eml_node(level3[0][0], level3[1][0], level3[0][1], level3[1][1], level3[0][2], level3[1][2], level3[0][3], level3[1][3], alpha, max_abs),
        _eml_node(level3[2][0], level3[3][0], level3[2][1], level3[3][1], level3[2][2], level3[3][2], level3[2][3], level3[3][3], alpha, max_abs),
    )
    level5 = _eml_node(level4[0][0], level4[1][0], level4[0][1], level4[1][1], level4[0][2], level4[1][2], level4[0][3], level4[1][3], alpha, max_abs)

    if depth == 1:
        root_value = level1[0][0]
        root_valid = level1[0][1]
        root_domain = level1[0][2]
        root_overflow = level1[0][3]
    elif depth == 2:
        root_value = level2[0][0]
        root_valid = level2[0][1]
        root_domain = level2[0][2]
        root_overflow = level2[0][3]
    elif depth == 3:
        root_value = level3[0][0]
        root_valid = level3[0][1]
        root_domain = level3[0][2]
        root_overflow = level3[0][3]
    elif depth == 4:
        root_value = level4[0][0]
        root_valid = level4[0][1]
        root_domain = level4[0][2]
        root_overflow = level4[0][3]
    else:
        root_value = level5[0]
        root_valid = level5[1]
        root_domain = level5[2]
        root_overflow = level5[3]

    y = tl.load(target + offsets, mask=sample_mask, other=0.0)
    target_valid = sample_mask & _finite_mask(y, max_abs)
    root_valid = root_valid & target_valid
    residual = root_value - y
    loss_terms = tl.where(root_valid, residual * residual, 0.0)
    partial_offset = program_id * tiles + tile_id
    tl.store(partial_loss + partial_offset, tl.sum(loss_terms, axis=0))
    tl.store(partial_invalid + partial_offset, tl.sum(tl.where(sample_mask & (~root_valid), 1, 0), axis=0))
    tl.store(partial_domain + partial_offset, tl.sum(tl.where(sample_mask & root_domain, 1, 0), axis=0))
    tl.store(partial_overflow + partial_offset, tl.sum(tl.where(sample_mask & root_overflow, 1, 0), axis=0))

    cot = tl.where(root_valid, 2.0 * residual, 0.0)
    zero_grad = cot * 0.0

    if depth == 5:
        grad4 = (_left_grad(cot, level4[0][0], alpha), _right_grad(cot, level4[1][0]))
    elif depth == 4:
        grad4 = (cot, zero_grad)
    else:
        grad4 = (zero_grad, zero_grad)

    if depth >= 4:
        grad3 = (
            _left_grad(grad4[0], level3[0][0], alpha),
            _right_grad(grad4[0], level3[1][0]),
            _left_grad(grad4[1], level3[2][0], alpha),
            _right_grad(grad4[1], level3[3][0]),
        )
    elif depth == 3:
        grad3 = (cot, zero_grad, zero_grad, zero_grad)
    else:
        grad3 = (zero_grad, zero_grad, zero_grad, zero_grad)

    if depth >= 3:
        grad2 = (
            _left_grad(grad3[0], level2[0][0], alpha),
            _right_grad(grad3[0], level2[1][0]),
            _left_grad(grad3[1], level2[2][0], alpha),
            _right_grad(grad3[1], level2[3][0]),
            _left_grad(grad3[2], level2[4][0], alpha),
            _right_grad(grad3[2], level2[5][0]),
            _left_grad(grad3[3], level2[6][0], alpha),
            _right_grad(grad3[3], level2[7][0]),
        )
    elif depth == 2:
        grad2 = (cot, zero_grad, zero_grad, zero_grad, zero_grad, zero_grad, zero_grad, zero_grad)
    else:
        grad2 = (zero_grad, zero_grad, zero_grad, zero_grad, zero_grad, zero_grad, zero_grad, zero_grad)

    if depth >= 2:
        grad1 = (
            _left_grad(grad2[0], level1[0][0], alpha),
            _right_grad(grad2[0], level1[1][0]),
            _left_grad(grad2[1], level1[2][0], alpha),
            _right_grad(grad2[1], level1[3][0]),
            _left_grad(grad2[2], level1[4][0], alpha),
            _right_grad(grad2[2], level1[5][0]),
            _left_grad(grad2[3], level1[6][0], alpha),
            _right_grad(grad2[3], level1[7][0]),
            _left_grad(grad2[4], level1[8][0], alpha),
            _right_grad(grad2[4], level1[9][0]),
            _left_grad(grad2[5], level1[10][0], alpha),
            _right_grad(grad2[5], level1[11][0]),
            _left_grad(grad2[6], level1[12][0], alpha),
            _right_grad(grad2[6], level1[13][0]),
            _left_grad(grad2[7], level1[14][0], alpha),
            _right_grad(grad2[7], level1[15][0]),
        )
    elif depth == 1:
        grad1 = (
            cot,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
        )
    else:
        grad1 = (
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
            zero_grad,
        )

    if depth >= 1:
        grad0 = (
            _left_grad(grad1[0], values0[0], alpha),
            _right_grad(grad1[0], values0[1]),
            _left_grad(grad1[1], values0[2], alpha),
            _right_grad(grad1[1], values0[3]),
            _left_grad(grad1[2], values0[4], alpha),
            _right_grad(grad1[2], values0[5]),
            _left_grad(grad1[3], values0[6], alpha),
            _right_grad(grad1[3], values0[7]),
            _left_grad(grad1[4], values0[8], alpha),
            _right_grad(grad1[4], values0[9]),
            _left_grad(grad1[5], values0[10], alpha),
            _right_grad(grad1[5], values0[11]),
            _left_grad(grad1[6], values0[12], alpha),
            _right_grad(grad1[6], values0[13]),
            _left_grad(grad1[7], values0[14], alpha),
            _right_grad(grad1[7], values0[15]),
            _left_grad(grad1[8], values0[16], alpha),
            _right_grad(grad1[8], values0[17]),
            _left_grad(grad1[9], values0[18], alpha),
            _right_grad(grad1[9], values0[19]),
            _left_grad(grad1[10], values0[20], alpha),
            _right_grad(grad1[10], values0[21]),
            _left_grad(grad1[11], values0[22], alpha),
            _right_grad(grad1[11], values0[23]),
            _left_grad(grad1[12], values0[24], alpha),
            _right_grad(grad1[12], values0[25]),
            _left_grad(grad1[13], values0[26], alpha),
            _right_grad(grad1[13], values0[27]),
            _left_grad(grad1[14], values0[28], alpha),
            _right_grad(grad1[14], values0[29]),
            _left_grad(grad1[15], values0[30], alpha),
            _right_grad(grad1[15], values0[31]),
        )

    for param_slot in tl.static_range(0, 32):
        if param_slot < parameter_slots:
            total = zero_grad
            for leaf in tl.static_range(0, 32):
                if leaf < leaf_count:
                    leaf_type = tl.load(leaf_types + program_id * type_stride0 + leaf * type_stride1)
                    leaf_index = tl.load(leaf_indices + program_id * index_stride0 + leaf * index_stride1)
                    safe_leaf_grad = tl.where(_finite_mask(grad0[leaf], max_abs), grad0[leaf], zero_grad)
                    total += tl.where((leaf_type == 2) & (leaf_index == param_slot), safe_leaf_grad, zero_grad)
            tl.store(
                partial_grad + (program_id * tiles + tile_id) * parameter_slots + param_slot,
                tl.sum(total, axis=0),
            )


@triton.jit
def _reduce_mse_grad_partials_kernel(
    partial_loss,
    partial_grad,
    partial_invalid,
    partial_domain,
    partial_overflow,
    losses,
    gradients,
    invalid_fraction,
    domain_violation_fraction,
    overflow_fraction,
    tiles: tl.constexpr,
    samples: tl.constexpr,
    parameter_slots: tl.constexpr,
    block_t: tl.constexpr,
):
    program_id = tl.program_id(0)
    offsets = tl.arange(0, block_t)
    mask = offsets < tiles
    partial_base = program_id * tiles + offsets

    loss_sum = tl.sum(tl.load(partial_loss + partial_base, mask=mask, other=0.0), axis=0)
    invalid = tl.sum(tl.load(partial_invalid + partial_base, mask=mask, other=0), axis=0)
    domain = tl.sum(tl.load(partial_domain + partial_base, mask=mask, other=0), axis=0)
    overflow = tl.sum(tl.load(partial_overflow + partial_base, mask=mask, other=0), axis=0)
    rejected = invalid > 0
    loss = tl.where(rejected, float("inf"), loss_sum / samples)
    tl.store(losses + program_id, loss)
    tl.store(invalid_fraction + program_id, invalid / samples)
    tl.store(domain_violation_fraction + program_id, domain / samples)
    tl.store(overflow_fraction + program_id, overflow / samples)

    for param_slot in tl.static_range(0, 32):
        if param_slot < parameter_slots:
            grad_vals = tl.load(
                partial_grad + (program_id * tiles + offsets) * parameter_slots + param_slot,
                mask=mask,
                other=0.0,
            )
            grad = tl.sum(grad_vals, axis=0) / samples
            tl.store(gradients + program_id * parameter_slots + param_slot, tl.where(rejected, 0.0, grad))


def _check_inputs(
    X: torch.Tensor,
    target: torch.Tensor,
    leaf_types: torch.Tensor,
    leaf_indices: torch.Tensor,
    parameters: torch.Tensor,
    depth: int,
) -> tuple[int, int, int, int]:
    if not X.is_cuda:
        raise ValueError("fused EML forest scoring requires CUDA tensors")
    if X.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"expected float32 or float64 X, got {X.dtype}")
    if target.device != X.device or parameters.device != X.device:
        raise ValueError("X, target, and parameters must be on the same device")
    if target.dtype != X.dtype or parameters.dtype != X.dtype:
        raise TypeError("X, target, and parameters must share dtype")
    if leaf_types.device != X.device or leaf_indices.device != X.device:
        raise ValueError("leaf metadata must be on the same device as X")
    if leaf_types.ndim != 2 or leaf_indices.ndim != 2:
        raise ValueError("leaf_types and leaf_indices must be [programs, leaves]")
    if tuple(leaf_types.shape) != tuple(leaf_indices.shape):
        raise ValueError("leaf_types and leaf_indices must have identical shape")
    if parameters.ndim != 2:
        raise ValueError("parameters must be [programs, parameter_slots]")
    programs, leaf_count = map(int, leaf_types.shape)
    samples, variables = map(int, X.shape)
    if int(parameters.shape[0]) != programs:
        raise ValueError("parameters and leaf metadata disagree on program count")
    if target.ndim != 1 or int(target.shape[0]) != samples:
        raise ValueError("target must be [samples]")
    if depth < 1 or depth > MAX_DEPTH:
        raise ValueError(f"fused EML forest scoring supports depth in [1, {MAX_DEPTH}], got {depth}")
    expected_leaves = 1 << int(depth)
    if leaf_count != expected_leaves:
        raise ValueError(f"expected {expected_leaves} leaves for depth {depth}, got {leaf_count}")
    parameter_slots = int(parameters.shape[1])
    if parameter_slots > MAX_PARAMETER_SLOTS:
        raise ValueError(f"fused EML forest scoring supports at most {MAX_PARAMETER_SLOTS} parameter slots")
    return programs, samples, variables, parameter_slots


def fused_eml_forest_mse_and_grad(
    X: torch.Tensor,
    target: torch.Tensor,
    leaf_types: torch.Tensor,
    leaf_indices: torch.Tensor,
    parameters: torch.Tensor,
    *,
    depth: int,
    alpha: float = 0.01,
    block_n: int = DEFAULT_BLOCK_N,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score a compact EML forest and return loss, grad, and diagnostics.

    The main Triton kernel spans ``(program, sample_tile)`` and evaluates the
    tree, residual, loss partial, and parameter pullback in one launch.  A
    second reduction kernel combines sample tiles into per-program losses and
    gradients.
    """
    programs, samples, variables, parameter_slots = _check_inputs(
        X,
        target,
        leaf_types,
        leaf_indices,
        parameters,
        int(depth),
    )
    X = X.contiguous()
    target = target.contiguous()
    leaf_types = leaf_types.contiguous()
    leaf_indices = leaf_indices.contiguous()
    parameters = parameters.contiguous()
    tiles = triton.cdiv(samples, int(block_n))
    partial_loss = torch.empty((programs, tiles), device=X.device, dtype=X.dtype)
    partial_grad = torch.empty((programs, tiles, parameter_slots), device=X.device, dtype=X.dtype)
    partial_invalid = torch.empty((programs, tiles), device=X.device, dtype=torch.int32)
    partial_domain = torch.empty((programs, tiles), device=X.device, dtype=torch.int32)
    partial_overflow = torch.empty((programs, tiles), device=X.device, dtype=torch.int32)

    max_abs = float(torch.finfo(X.dtype).max)
    grid = (programs, tiles)
    _fused_eml_mse_grad_partials_kernel[grid](
        X,
        target,
        leaf_types,
        leaf_indices,
        parameters,
        partial_loss,
        partial_grad,
        partial_invalid,
        partial_domain,
        partial_overflow,
        samples,
        variables,
        parameter_slots,
        1 << int(depth),
        tiles,
        X.stride(0),
        X.stride(1),
        leaf_types.stride(0),
        leaf_types.stride(1),
        leaf_indices.stride(0),
        leaf_indices.stride(1),
        parameters.stride(0),
        parameters.stride(1) if parameter_slots else 1,
        int(depth),
        float(alpha),
        max_abs,
        block_n=int(block_n),
        num_warps=4,
        num_stages=3,
    )

    losses = torch.empty((programs,), device=X.device, dtype=X.dtype)
    gradients = torch.empty((programs, parameter_slots), device=X.device, dtype=X.dtype)
    invalid_fraction = torch.empty((programs,), device=X.device, dtype=X.dtype)
    domain_fraction = torch.empty((programs,), device=X.device, dtype=X.dtype)
    overflow_fraction = torch.empty((programs,), device=X.device, dtype=X.dtype)
    block_t = triton.next_power_of_2(tiles)
    if block_t > 4096:
        raise ValueError("too many sample tiles for the one-pass MVP reduction")
    _reduce_mse_grad_partials_kernel[(programs,)](
        partial_loss,
        partial_grad,
        partial_invalid,
        partial_domain,
        partial_overflow,
        losses,
        gradients,
        invalid_fraction,
        domain_fraction,
        overflow_fraction,
        tiles,
        samples,
        parameter_slots,
        block_t=int(block_t),
        num_warps=1,
        num_stages=3,
    )
    return losses, gradients, invalid_fraction, domain_fraction, overflow_fraction
