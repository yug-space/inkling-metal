#include <metal_stdlib>
using namespace metal;

// For each route, find its next occurrence of the same expert and pair even
// occurrences with odd occurrences. Only the first route in each pair computes.
kernel void kernel_humanify_nvfp4_routes(
        constant ulong * strides [[buffer(0)]],
        device const int * ids [[buffer(1)]],
        device uint * partners [[buffer(2)]],
        uint3 thread_position_in_grid [[thread_position_in_grid]]) {
    const ulong id_stride = strides[0];
    const uint route_count = uint(strides[4]) * 8;
    // BEGIN MLX BODY
    const uint slot = thread_position_in_grid.x;
    if (slot >= route_count) {
        return;
    }
    const int expert = ids[(slot / 8) * id_stride + slot % 8];
    uint next = route_count;
    uint previous = 0;
    if (expert >= 0) {
        for (uint i = 0; i < route_count; ++i) {
            if (ids[(i / 8) * id_stride + i % 8] == expert) {
                previous += i < slot;
                if (i > slot) {
                    next = i;
                    break;
                }
            }
        }
    }
    partners[slot] = (previous & 1) ? route_count + 1 : next;
    // END MLX BODY
}
