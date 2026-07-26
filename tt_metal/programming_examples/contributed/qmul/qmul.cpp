// SPDX-FileCopyrightText: © 2026 RQM Technologies LLC
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace tt;
using namespace tt::tt_metal;

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

namespace {

constexpr uint32_t kComponents = 4;
constexpr uint32_t kTileWidth = 32;
constexpr uint32_t kTileHeight = 32;
constexpr uint32_t kElementsPerTile = kTileWidth * kTileHeight;
constexpr uint32_t kItemsPerTile = kElementsPerTile;
constexpr uint32_t kTileBytes = kElementsPerTile * sizeof(float);
constexpr float kAtol = 1.0e-4F;
constexpr float kRtol = 1.0e-4F;

struct Config {
    uint32_t n = 128;
    int device_id = 0;
    bool host_check = false;
};

struct Validation {
    uint64_t values = 0;
    uint64_t failures = 0;
    uint64_t nonfinite = 0;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    double checksum = 0.0;
};

uint32_t parse_positive_u32(std::string_view text, std::string_view option) {
    std::size_t consumed = 0;
    const auto value = std::stoull(std::string(text), &consumed);
    if (consumed != text.size() || value == 0 || value > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string(option) + " must be a positive uint32");
    }
    return static_cast<uint32_t>(value);
}

uint32_t parse_u32(std::string_view text, std::string_view option) {
    std::size_t consumed = 0;
    const auto value = std::stoull(std::string(text), &consumed);
    if (consumed != text.size() || value > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string(option) + " must be a uint32");
    }
    return static_cast<uint32_t>(value);
}

Config parse_args(int argc, char** argv) {
    Config config;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto value_after = [&]() -> std::string_view {
            if (++i >= argc) {
                throw std::runtime_error("missing value after " + std::string(arg));
            }
            return argv[i];
        };
        if (arg == "--n") {
            config.n = parse_positive_u32(value_after(), "--n");
        } else if (arg == "--device") {
            const uint32_t device_id = parse_u32(value_after(), "--device");
            if (device_id > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error("--device is too large");
            }
            config.device_id = static_cast<int>(device_id);
        } else if (arg == "--host-check") {
            config.host_check = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0] << " [--n N] [--device DEVICE_ID] [--host-check]\n"
                      << "Batched FP32 Hamilton products; N defaults to 128 and N=4096 is supported.\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + std::string(arg));
        }
    }
    return config;
}

uint32_t float_to_word(float value) {
    uint32_t word = 0;
    std::memcpy(&word, &value, sizeof(word));
    return word;
}

float word_to_float(uint32_t word) {
    float value = 0.0F;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

float deterministic_value(uint32_t index, uint32_t salt) {
    uint32_t bits = index * 747796405U + salt * 2891336453U + 277803737U;
    bits ^= bits >> 16;
    bits *= 2246822519U;
    bits ^= bits >> 13;
    const int32_t centered = static_cast<int32_t>(bits % 20001U) - 10000;
    return static_cast<float>(centered) / 16384.0F;
}

std::vector<std::array<float, kComponents>> make_input(uint32_t n, uint32_t salt) {
    std::vector<std::array<float, kComponents>> values(n);
    for (uint32_t item = 0; item < n; ++item) {
        for (uint32_t component = 0; component < kComponents; ++component) {
            values[item][component] = deterministic_value(item * kComponents + component, salt);
        }
    }
    return values;
}

std::array<double, kComponents> hamilton_product(
    const std::array<float, kComponents>& a, const std::array<float, kComponents>& b) {
    const double ar = a[0];
    const double ai = a[1];
    const double aj = a[2];
    const double ak = a[3];
    const double br = b[0];
    const double bi = b[1];
    const double bj = b[2];
    const double bk = b[3];
    return {
        ar * br - ai * bi - aj * bj - ak * bk,
        ar * bi + ai * br + aj * bk - ak * bj,
        ar * bj - ai * bk + aj * br + ak * bi,
        ar * bk + ai * bj - aj * bi + ak * br,
    };
}

std::vector<uint32_t> aos_to_planar_tiles(const std::vector<std::array<float, kComponents>>& aos) {
    const uint32_t component_tiles = (aos.size() + kItemsPerTile - 1) / kItemsPerTile;
    std::vector<uint32_t> planar(static_cast<size_t>(kComponents) * component_tiles * kElementsPerTile, 0);
    for (uint32_t item = 0; item < aos.size(); ++item) {
        const uint32_t tile = item / kItemsPerTile;
        const uint32_t offset = item % kItemsPerTile;
        for (uint32_t component = 0; component < kComponents; ++component) {
            const size_t index = (static_cast<size_t>(component) * component_tiles + tile) * kElementsPerTile + offset;
            planar[index] = float_to_word(aos[item][component]);
        }
    }
    return planar;
}

std::vector<std::array<float, kComponents>> planar_tiles_to_aos(const std::vector<uint32_t>& planar, uint32_t n) {
    const uint32_t component_tiles = (n + kItemsPerTile - 1) / kItemsPerTile;
    const size_t expected_words = static_cast<size_t>(kComponents) * component_tiles * kElementsPerTile;
    if (planar.size() != expected_words) {
        throw std::runtime_error("unexpected output buffer size");
    }
    std::vector<std::array<float, kComponents>> aos(n);
    for (uint32_t item = 0; item < n; ++item) {
        const uint32_t tile = item / kItemsPerTile;
        const uint32_t offset = item % kItemsPerTile;
        for (uint32_t component = 0; component < kComponents; ++component) {
            const size_t index = (static_cast<size_t>(component) * component_tiles + tile) * kElementsPerTile + offset;
            aos[item][component] = word_to_float(planar[index]);
        }
    }
    return aos;
}

void apply_contract_cases(
    std::vector<std::array<float, kComponents>>& a, std::vector<std::array<float, kComponents>>& b) {
    if (!a.empty()) {
        a[0] = {1.0F, 0.0F, 0.0F, 0.0F};
    }
    if (a.size() > 1) {
        b[1] = {1.0F, 0.0F, 0.0F, 0.0F};
    }
    if (a.size() > 2) {
        a[2] = {0.0F, 0.5F, -0.25F, 0.75F};
        b[2] = {0.0F, -0.125F, 0.625F, 0.375F};
    }
    if (a.size() > 3) {
        a[3] = {0.25F, -0.5F, 0.75F, -0.125F};
        b[3] = {-0.375F, 0.625F, -0.25F, 0.5F};
    }
}

void run_host_check(uint32_t n) {
    auto a = make_input(n, 11);
    auto b = make_input(n, 29);
    apply_contract_cases(a, b);

    const auto a_round_trip = planar_tiles_to_aos(aos_to_planar_tiles(a), n);
    const auto b_round_trip = planar_tiles_to_aos(aos_to_planar_tiles(b), n);
    if (a_round_trip != a || b_round_trip != b) {
        throw std::runtime_error("AoS/planar tile round trip changed a logical value or lane");
    }

    double checksum = 0.0;
    for (uint32_t item = 0; item < n; ++item) {
        const auto product = hamilton_product(a[item], b[item]);
        for (uint32_t component = 0; component < kComponents; ++component) {
            if (!std::isfinite(product[component])) {
                throw std::runtime_error("host golden produced a nonfinite value");
            }
            checksum += product[component] * static_cast<double>(1 + (item * kComponents + component) % 251);
        }
    }
    if (n > 2 && hamilton_product(a[2], b[2]) == hamilton_product(b[2], a[2])) {
        throw std::runtime_error("noncommutative contract case did not distinguish a*b from b*a");
    }

    std::cout << std::scientific << std::setprecision(6) << "qmul host-check: PASS\n"
              << "  N=" << n << " validated_values=" << static_cast<uint64_t>(n) * kComponents
              << " checksum=" << checksum << "\n"
              << "  device_access=false\n";
}

void create_float32_cb(Program& program, const CoreRangeSet& cores, tt::CBIndex cb) {
    constexpr uint32_t depth = 2;
    CreateCircularBuffer(
        program,
        cores,
        CircularBufferConfig(depth * kTileBytes, {{cb, DataFormat::Float32}}).set_page_size(cb, kTileBytes));
}

distributed::MeshWorkload create_workload(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const std::shared_ptr<distributed::MeshBuffer>& a,
    const std::shared_ptr<distributed::MeshBuffer>& b,
    const std::shared_ptr<distributed::MeshBuffer>& out,
    uint32_t component_tiles,
    uint32_t& core_count) {
    Program program = CreateProgram();
    const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
    const uint32_t available_cores = static_cast<uint32_t>(grid.x * grid.y);
    const uint32_t active_cores = std::min(component_tiles, available_cores);
    const CoreRangeSet requested_cores = num_cores_to_corerangeset(active_cores, grid, true);
    const auto [used_cores, all_cores, group_1, group_2, tiles_1, tiles_2] =
        split_work_to_cores(requested_cores, component_tiles, true);
    core_count = used_cores;

    for (uint32_t component = 0; component < 8; ++component) {
        create_float32_cb(
            program, all_cores, static_cast<tt::CBIndex>(static_cast<uint32_t>(tt::CBIndex::c_0) + component));
    }
    for (uint32_t component = 0; component < kComponents; ++component) {
        create_float32_cb(
            program, all_cores, static_cast<tt::CBIndex>(static_cast<uint32_t>(tt::CBIndex::c_16) + component));
    }

    std::vector<uint32_t> reader_compile_args;
    TensorAccessorArgs(*a).append_to(reader_compile_args);
    TensorAccessorArgs(*b).append_to(reader_compile_args);
    std::vector<uint32_t> writer_compile_args;
    TensorAccessorArgs(*out).append_to(writer_compile_args);

    const auto reader = CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "contributed/qmul/kernels/reader.cpp",
        all_cores,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = reader_compile_args});
    const auto writer = CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "contributed/qmul/kernels/writer.cpp",
        all_cores,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
            .compile_args = writer_compile_args});

    std::vector<UnpackToDestMode> unpack_modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (uint32_t component = 0; component < 8; ++component) {
        unpack_modes[static_cast<uint32_t>(tt::CBIndex::c_0) + component] = UnpackToDestMode::UnpackToDestFp32;
    }
    const auto compute = CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "contributed/qmul/kernels/compute.cpp",
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .unpack_to_dest_mode = unpack_modes,
            .math_approx_mode = false,
        });

    uint32_t start_tile = 0;
    for (const auto& [group, tiles_per_core] : {std::pair{group_1, tiles_1}, std::pair{group_2, tiles_2}}) {
        for (const auto& range : group.ranges()) {
            for (const CoreCoord& core : range) {
                SetRuntimeArgs(
                    program, reader, core, {a->address(), b->address(), tiles_per_core, start_tile, component_tiles});
                SetRuntimeArgs(program, compute, core, {tiles_per_core});
                SetRuntimeArgs(program, writer, core, {out->address(), tiles_per_core, start_tile, component_tiles});
                start_tile += tiles_per_core;
            }
        }
    }
    if (start_tile != component_tiles) {
        throw std::runtime_error("work split did not cover every component tile");
    }

    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    return workload;
}

Validation validate(
    const std::vector<std::array<float, kComponents>>& a,
    const std::vector<std::array<float, kComponents>>& b,
    const std::vector<std::array<float, kComponents>>& actual) {
    Validation result{.values = static_cast<uint64_t>(a.size()) * kComponents};
    for (size_t item = 0; item < a.size(); ++item) {
        const auto expected = hamilton_product(a[item], b[item]);
        for (uint32_t component = 0; component < kComponents; ++component) {
            const double actual_value = actual[item][component];
            if (!std::isfinite(actual_value)) {
                ++result.nonfinite;
                ++result.failures;
                continue;
            }
            result.checksum += actual_value * static_cast<double>(1 + (item * kComponents + component) % 251);
            const double abs_error = std::abs(actual_value - expected[component]);
            const double rel_error =
                std::abs(expected[component]) > kAtol ? abs_error / std::abs(expected[component]) : 0.0;
            result.max_abs_error = std::max(result.max_abs_error, abs_error);
            result.max_rel_error = std::max(result.max_rel_error, rel_error);
            if (abs_error > kAtol + kRtol * std::abs(expected[component])) {
                ++result.failures;
            }
        }
    }
    return result;
}

Validation run(const Config& config, uint32_t& core_count) {
    auto a_host = make_input(config.n, 11);
    auto b_host = make_input(config.n, 29);
    apply_contract_cases(a_host, b_host);
    const auto a_planar = aos_to_planar_tiles(a_host);
    const auto b_planar = aos_to_planar_tiles(b_host);

    auto mesh_device = distributed::MeshDevice::create_unit_mesh(config.device_id);
    bool device_closed = false;
    try {
        auto& command_queue = mesh_device->mesh_command_queue();
        const uint32_t component_tiles = (config.n + kItemsPerTile - 1) / kItemsPerTile;
        const uint32_t bytes = kComponents * component_tiles * kTileBytes;
        const distributed::DeviceLocalBufferConfig local_config{
            .page_size = kTileBytes, .buffer_type = BufferType::DRAM};
        const distributed::ReplicatedBufferConfig buffer_config{.size = bytes};
        auto a = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
        auto b = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
        auto out = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());

        distributed::EnqueueWriteMeshBuffer(command_queue, a, a_planar, false);
        distributed::EnqueueWriteMeshBuffer(command_queue, b, b_planar, false);
        auto workload = create_workload(mesh_device, a, b, out, component_tiles, core_count);
        distributed::EnqueueMeshWorkload(command_queue, workload, true);

        std::vector<uint32_t> out_planar;
        distributed::EnqueueReadMeshBuffer(command_queue, out_planar, out, true);
        const auto out_host = planar_tiles_to_aos(out_planar, config.n);
        const auto result = validate(a_host, b_host, out_host);
        device_closed = mesh_device->close();
        if (!device_closed) {
            throw std::runtime_error("MeshDevice did not close cleanly");
        }
        return result;
    } catch (...) {
        if (!device_closed) {
            mesh_device->close();
        }
        throw;
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Config config = parse_args(argc, argv);
        if (config.host_check) {
            run_host_check(config.n);
            return 0;
        }
        uint32_t core_count = 0;
        const Validation validation = run(config, core_count);
        const bool passed = validation.failures == 0 && validation.nonfinite == 0;
        std::cout << std::scientific << std::setprecision(6) << "qmul: " << (passed ? "PASS" : "FAIL") << "\n"
                  << "  N=" << config.n << " dtype=FP32 layout=planar_tiles workers=" << core_count << "\n"
                  << "  validated_values=" << validation.values << " failures=" << validation.failures
                  << " nonfinite=" << validation.nonfinite << "\n"
                  << "  atol=" << kAtol << " rtol=" << kRtol << " max_abs_error=" << validation.max_abs_error
                  << " max_rel_error=" << validation.max_rel_error << " checksum=" << validation.checksum << "\n"
                  << "  device_closed=true\n"
                  << "  This is one correctness run on the local device; benchmark=false; "
                     "performance_claim=false\n";
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "qmul failed: " << error.what() << "\n";
        return 2;
    }
}
