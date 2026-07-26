# FP32 Quaternion Multiplication

This structured-compute example combines fixed cross-lane dependencies,
noncommutative arithmetic, multicore tile distribution, SFPU computation,
circular-buffer reuse, deterministic padding, and logical-layout restoration.
It computes batched Hamilton products over ordinary `[N, 4]` FP32 quaternions
in `[real, i, j, k]` order:

```text
c0 = a0*b0 - a1*b1 - a2*b2 - a3*b3
c1 = a0*b1 + a1*b0 + a2*b3 - a3*b2
c2 = a0*b2 - a1*b3 + a2*b0 + a3*b1
c3 = a0*b3 + a1*b2 - a2*b1 + a3*b0
```

Operand order matters: quaternion multiplication is noncommutative, and this
example always computes `a * b`. The host converts AoS inputs to four planar
32x32 component-tile streams per operand, zero-pads the last tile, and restores
AoS order after execution. Component tiles are split row-major over
`min(component_tiles, available_cores)`. Data-movement kernels only move and
synchronize tiles; Hamilton arithmetic lives in the Tensix/SFPU compute kernel.

Configure the programming examples and build only this target from the tt-metal
root:

```bash
./build_metal.sh --build-programming-examples \
  --build-dir build --configure-only \
  --without-distributed --without-python-bindings \
  --disable-unity-builds --disable-profiler
cmake --build build --target qmul
```

Run the default correctness case or the larger supported case:

```bash
./build/programming_examples/contributed/qmul
./build/programming_examples/contributed/qmul --n 4096
```

Without device access, exercise the actual C++ input generation, zero-padded
AoS-to-planar packing, planar-to-AoS restoration, Float64 golden calculation,
and noncommutative contract case:

```bash
./build/programming_examples/contributed/qmul --host-check --n 128
./build/programming_examples/contributed/qmul --host-check --n 4096
```

The example uses deterministic positive, negative, identity, pure-imaginary,
and mixed inputs. It validates all `4*N` outputs against an independent float64
host calculation with `atol=rtol=1e-4`, and returns nonzero on any mismatch or
nonfinite output. A successful summary begins with `qmul: PASS` and reports the
item/value counts, worker count, errors, nonfinite count, and checksum.
It also reports `device_closed=true` after a successful device close.

This is a single-device correctness example. It is not a stable benchmark, an
acceleration claim, or inherited evidence from the source project. It does not
define a native quaternion type or a TT-NN operator.

For a standalone installed-package build, configure this directory with CMake
and a discoverable `TT-Metalium` package.

This example was adapted from the independently developed RQM Technologies
`tt-rqm-kernels` project; that attribution does not imply Tenstorrent
endorsement.
