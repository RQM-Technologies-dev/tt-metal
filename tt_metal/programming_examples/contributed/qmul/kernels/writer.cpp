// SPDX-FileCopyrightText: © 2026 RQM Technologies LLC
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile_count = get_arg_val<uint32_t>(1);
    const uint32_t start_tile = get_arg_val<uint32_t>(2);
    const uint32_t component_tiles = get_arg_val<uint32_t>(3);

    constexpr uint32_t first_output_cb = static_cast<uint32_t>(tt::CBIndex::c_16);
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);

    for (uint32_t local_tile = 0; local_tile < tile_count; ++local_tile) {
        const uint32_t tile = start_tile + local_tile;
        for (uint32_t component = 0; component < 4; ++component) {
            const uint32_t cb = first_output_cb + component;
            const uint32_t page = component * component_tiles + tile;
            cb_wait_front(cb, 1);
            noc_async_write_page(page, out, get_read_ptr(cb));
        }
        noc_async_write_barrier();
        for (uint32_t component = 0; component < 4; ++component) {
            cb_pop_front(first_output_cb + component, 1);
        }
    }
}
