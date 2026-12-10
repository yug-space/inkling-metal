#include <metal_stdlib>
using namespace metal;

kernel void kernel_humanify_routed_lora(
        constant uint * shape [[buffer(0)]],
        device const half * weights [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device const int * ids [[buffer(3)]],
        device float * out [[buffer(4)]],
        uint3 thread_position_in_grid [[thread_position_in_grid]],
        ushort thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
    const uint rank = shape[0], rows = shape[1], input_routes = shape[2];
    const bool split = shape[3] != 0;
    // BEGIN MLX BODY
    // Eight SIMD lanes cooperate on each row, using float32 accumulators.
    // Each SIMD group handles four output rows for the same selected expert.
    const uint lane = thread_index_in_simdgroup & 7;
    const uint row = thread_position_in_grid.x / 8;
    const uint route = thread_position_in_grid.y;
    const int expert = ids[route];
    if (expert < 0) {
        if (lane == 0) { out[route * rows + row] = 0; }
        return;
    }
    const uint row_start = (expert * rows + row) * rank;
    const uint x_start = (route % input_routes) * rank;
    const uint width = split ? rank / 2 : rank;
    const uint offset = split && row >= rows / 2 ? width : 0;
    float sum = 0;
    for (uint k = 4 * lane; k < width; k += 32) {
        const float4 w = float4(*(device const half4 *)(weights + row_start + offset + k));
        const float4 v = *(device const float4 *)(x + x_start + offset + k);
        sum += dot(w, v);
    }
    sum += simd_shuffle_down(sum, 4);
    sum += simd_shuffle_down(sum, 2);
    sum += simd_shuffle_down(sum, 1);
    if (lane == 0) {
        out[route * rows + row] = sum;
    }
    // END MLX BODY
}
