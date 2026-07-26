#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 RQM Technologies LLC
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class QmulSourceContractTests(unittest.TestCase):
    def test_hamilton_sign_patterns_are_explicit(self) -> None:
        compute = (ROOT / "kernels/compute.cpp").read_text()
        expected = (
            "0, 4, 1, 5, true, 2, 6, true, 3, 7, true",
            "0, 5, 1, 4, false, 2, 7, false, 3, 6, true",
            "0, 6, 1, 7, true, 2, 4, false, 3, 5, false",
            "0, 7, 1, 6, false, 2, 5, true, 3, 4, false",
        )
        for pattern in expected:
            self.assertIn(pattern, compute)

    def test_data_movement_kernels_contain_no_hamilton_arithmetic(self) -> None:
        for name in ("reader.cpp", "writer.cpp"):
            source = (ROOT / "kernels" / name).read_text()
            self.assertNotIn("qmul_", source)
            self.assertNotIn("sfpi::", source)
            self.assertIn("noc_async_", source)

    def test_host_has_current_mesh_and_validation_surface(self) -> None:
        host = (ROOT / "qmul.cpp").read_text()
        for token in (
            "MeshDevice::create_unit_mesh",
            "MeshBuffer::create",
            "MeshWorkload",
            "EnqueueMeshWorkload",
            "hamilton_product",
            "validated_values",
            "nonfinite",
            "checksum",
            "benchmark=false",
            "mesh_device->close()",
            "return passed ? 0 : 1",
            "kItemsPerTile = kElementsPerTile",
            "run_host_check(config.n)",
            "device_access=false",
            "device_closed=true",
        ):
            self.assertIn(token, host)

    def test_host_packing_is_lane_preserving_and_zero_padded(self) -> None:
        host = (ROOT / "qmul.cpp").read_text()
        self.assertIn("std::vector<uint32_t> planar(", host)
        self.assertIn("component) * component_tiles + tile", host)
        self.assertIn("planar[index] = float_to_word(aos[item][component])", host)
        self.assertIn("aos[item][component] = word_to_float(planar[index])", host)

    def test_parent_cmake_registers_qmul(self) -> None:
        cmake = (ROOT.parent / "CMakeLists.txt").read_text()
        self.assertIn("qmul/qmul.cpp", cmake)
        self.assertIn('CREATE_PGM_EXAMPLES_EXE("${QMUL_SRCS}" "contributed")', cmake)


if __name__ == "__main__":
    unittest.main()
