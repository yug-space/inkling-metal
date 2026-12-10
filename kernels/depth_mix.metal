#include <metal_stdlib>
using namespace metal;

kernel void kernel_humanify_depth_mix(
        constant uint & depth [[buffer(0)]], constant float & scale [[buffer(1)]],
        device const float * logits [[buffer(2)]], device const float * states [[buffer(3)]],
        device float * out [[buffer(4)]], uint3 thread_position_in_grid [[thread_position_in_grid]],
        ushort thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
    // BEGIN MLX BODY
    // The first lanes of each SIMD group normalize the depth logits. All lanes
    // reuse those probabilities while producing four adjacent embedding channels.
    const uint lane = thread_index_in_simdgroup;
    const float score = lane < depth ? logits[lane] * scale : -INFINITY;
    const float peak = simd_max(score);
    const float numer = exp(score - peak);
    const float probability = numer / simd_sum(numer);
    const uint column = thread_position_in_grid.x * 4;
    float4 result = 0;
    for (uint block = 0; block < depth; ++block) {
        const float weight = simd_shuffle(probability, ushort(block));
        const float4 value = *(device const float4 *)(states + block * 2304 + column);
        result = fma(value, weight, result);
    }
    *(device float4 *)(out + column) = result;
    // END MLX BODY
}
