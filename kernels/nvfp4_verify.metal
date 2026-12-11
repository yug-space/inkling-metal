#include <metal_stdlib>
using namespace metal;

// Pair two routes to the same expert so they can share the packed weight read.
// Each SIMD group computes one output row. Only the first route of a pair runs it.
kernel void kernel_humanify_nvfp4_verify(
        constant ulong * strides [[buffer(0)]],
        device const uchar * weights [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device const int * ids [[buffer(3)]],
        device float * out [[buffer(4)]],
        device const uint * partners [[buffer(5)]],
        uint3 thread_position_in_grid [[thread_position_in_grid]],
        ushort thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
    const ulong id_stride = strides[0], token_stride = strides[1];
    const ulong route_stride = strides[2], input_routes = strides[3];
    const uint route_count = uint(strides[4]) * 8;
    // BEGIN MLX BODY
    const uint row = thread_position_in_grid.x / 32;
    const uint route = thread_position_in_grid.y;
    const uint token = thread_position_in_grid.z;
    const uint lane = thread_index_in_simdgroup;
    const uint slot = token * 8 + route;
    const int expert = ids[token * id_stride + route];

    if (expert < 0) {
        if (lane == 0) {
            out[slot * 2304 + row] = 0;
        }
        return;
    }

    const uint next = partners[slot];
    if (next > route_count) {
        return;
    }
    const bool paired = next < route_count;

    const uint group = lane / 8;
    const uint column = group * 16 + lane % 8;
    const ulong x_start = token * token_stride + (route % input_routes) * route_stride;
    const ulong next_start = paired ? (next / 8) * token_stride + ((next % 8) % input_routes) * route_stride : 0;
    const uint row_start = (expert * 2304 + row) * (18 * 36);
    const float levels[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    float first = 0, second = 0;

    for (uint block = 0; block < 18; ++block) {
        const uint base = row_start + block * 36;
        const uint code = weights[base + group];
        const uint exponent = (code >> 3) & 15;
        const uint mantissa = code & 7;
        const float scale = code == 127 ? 0.0f : exponent == 0 ? mantissa / 1024.0f :
            as_type<float>((exponent + 116u) << 23) * (8 + mantissa);
        const uint packed = weights[base + 4 + lane];
        const float lo = levels[packed & 7] * ((packed & 8) ? -1.0f : 1.0f);
        const float hi = levels[(packed >> 4) & 7] * ((packed & 128) ? -1.0f : 1.0f);
        const uint offset = block * 64 + column;
        const ulong k = x_start + offset;
        first += scale * (lo * x[k] + hi * x[k + 8]);
        if (paired) {
            const ulong k = next_start + offset;
            second += scale * (lo * x[k] + hi * x[k + 8]);
        }
    }
    first = simd_sum(first);
    second = simd_sum(second);
    if (lane == 0) {
        out[slot * 2304 + row] = first;
        if (paired) {
            out[next * 2304 + row] = second;
        }
    }
    // END MLX BODY
}
