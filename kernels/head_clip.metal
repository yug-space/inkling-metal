#include <metal_stdlib>
using namespace metal;

// One SIMD group clips one contiguous FP32 attention head during decoding.
// Inkling uses widths 16 and 128. A lane owns at most four channels.
kernel void kernel_humanify_head_clip(
        device const float * x [[buffer(0)]], device const float * scales [[buffer(1)]],
        constant uint & width [[buffer(2)]], constant bool & scaled [[buffer(3)]],
        constant float & threshold [[buffer(4)]], device float * out [[buffer(5)]],
        uint3 thread_position_in_grid [[thread_position_in_grid]],
        ushort thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
    // BEGIN MLX BODY
    const uint row = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    float values[4];
    float squares = 0.0f;
    for (uint k = lane; k < width; k += 32) {
        const uint i = row * width + k;
        const float v = scaled ? x[i] * scales[i] : x[i];
        values[k / 32] = v;
        squares = fma(v, v, squares);
    }
    const float factor = min(1.0f, threshold / (sqrt(simd_sum(squares)) + 1e-6f));
    for (uint k = lane; k < width; k += 32) {
        out[row * width + k] = values[k / 32] * factor;
    }
    // END MLX BODY
}
