#include <metal_stdlib>
using namespace metal;

kernel void kernel_humanify_nvfp4(
        constant ulong * strides [[buffer(0)]],
        device const uchar * weights [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device const int * ids [[buffer(3)]],
        device float * out [[buffer(4)]],
        uint3 thread_position_in_grid [[thread_position_in_grid]],
        ushort thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
    const ulong id_stride = strides[0], token_stride = strides[1];
    const ulong route_stride = strides[2], input_routes = strides[3];
    // BEGIN MLX BODY
    // One SIMD group computes a down-projection row for one routed expert and token.
    // Each lane reads a byte containing two E2M1 values and their shared UE4M3 scale.
    const uint row = thread_position_in_grid.x / 32;
    const uint route = thread_position_in_grid.y;
    const uint token = thread_position_in_grid.z;
    const uint lane = thread_index_in_simdgroup;
    const int expert = ids[token * id_stride + route];
    float sum = 0;
    if (expert >= 0) {
        const uint group = lane / 8;
        const uint column = group * 16 + lane % 8;
        const uint x_start = token * token_stride + (route % input_routes) * route_stride;
        const uint row_start = (expert * 2304 + row) * (18 * 36);
        const float levels[8] = {0, 1, 2, 3, 4, 6, 8, 12};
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
            const uint k = x_start + block * 64 + column;
            sum += scale * (lo * x[k] + hi * x[k + 8]);
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        out[(token * 8 + route) * 2304 + row] = sum;
    }
    // END MLX BODY
}
