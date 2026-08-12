# Two-Lane Nagel-Schreckenberg Traffic Simulation (OpenMP)

A parallel implementation of the Nagel-Schreckenberg cellular-automaton traffic
model on a two-lane circular road, with slow-start and lane-changing rules.

The simulation must reproduce the reference implementation's output **bit for
bit**, so all randomness is drawn from a fixed LCG in car-id order. Everything
in the design works around that constraint.

## Build

```sh
make all        # builds sim.debug and sim.perf
make clean
```

| Target | Flags | Purpose |
|---|---|---|
| `sim.perf` | `-Ofast` | benchmarking |
| `sim.debug` | `-DDEBUG -g` | dumps full per-timestep state to stderr |

Requires a C++20 compiler with OpenMP (`-Wall -Wextra -Werror -pedantic`).

> On macOS, `g++` is usually a symlink to Apple Clang, which ships without
> OpenMP. Use Homebrew GCC (`make CXX=g++-14`) or `brew install libomp`.

Thread count comes from `omp_get_max_threads()`, so set `OMP_NUM_THREADS` to
control it.

## Running

The program reads from **stdin** and writes the final state of the first 10
cars to stdout:

```sh
./sim.perf < inputs/in_1e6
```

`sim.debug` additionally writes every car's state at every timestep to stderr.
`outputs/out_debug_10` and `outputs/out_debug_100` are reference traces for
diffing against.

### Input format

```
n           number of cars
L           road length in cells
vmax        maximum velocity (cells/step)
p_dec       random deceleration probability
p_start     slow-start probability
steps       number of timesteps
seed        PRNG seed

lane pos v  ... one line per car, n lines
```

Generate inputs with `gen.py`:

```sh
python3 gen.py --n 1000000 --L 5000000 --vmax 5 --p-dec 0.3 --p-start 0.5 \
               --steps 1000 --seed 42 --out inputs/in_1e6
```

`--pos even|random` and `--vel zero|random` control the initial layout.

## Benchmarking

`run_bench.sh` times `sim.perf` against the reference binaries in
`executables/` on a SLURM cluster (uses `srun` and `perf stat -r 3`):

```sh
bash run_bench.sh i7-7700 inputs/in_1e6      # full report
bash run_bench.sh i7-7700 inputs/in_1e6 x    # summary only
```

Targets: `i7-7700`, `i7-13700`, `w5-3423`, `xs-4114`. Benchmark timings are
cached in `checker_cache/` and reused across runs; delete an entry to re-time.

## Design

### Layout

Car state is **structure-of-arrays** (`pos_`, `vel_`, `ln_`), indexed by car id,
so each hot loop streams one field and a cache line carries only useful values.
`cars_` is kept solely as an AoS view for the reporting hooks and is refreshed
once per timestep.

### One parallel region per timestep

`run()` opens a single `#pragma omp parallel` covering all six phases. Each
phase is a bare `#pragma omp for`, and the implicit barrier at the end of each
one enforces the ordering — so threads fork once per timestep instead of once
per phase.

```
decideLaneChanges       read-only  → should_change_lane_
applyLaneChanges        apply      → ln_
rebuildIndex                          lane membership changed
computeVelocities       read-only  → new_v_, new_deferred_
applyVelocitiesAndMove  apply      → vel_, pos_
rebuildIndex                          positions changed
```

Decisions are computed into scratch arrays before being applied, so no thread
mutates state another thread is still reading and every car sees the same
snapshot of its leader. This is what makes the result independent of thread
scheduling.

All six loops use `schedule(static)`, which matters: thread `t` owns the same
id range in every phase, so what it writes in one phase it reads back from its
own cache in the next, and first-touch NUMA placement stays stable across
timesteps.

### The spatial index

Physics here is entirely neighbour-relative — each car needs the gap to its
leader, and lane changes need the nearest car ahead and behind in the *other*
lane. `rebuildIndex()` maintains:

- `lane0_idx_` / `lane1_idx_` — car ids per lane, sorted by position
- `next_in_lane_[i]` — the car directly ahead of `i` in its own lane

Own-lane leader lookup is then O(1) and cross-lane queries are O(log n) binary
searches, instead of an O(n) scan per car. It is rebuilt twice per timestep
because lane changes invalidate membership and movement invalidates ordering.

The rebuild is a lock-free parallel bucket sort. Positions are bounded
integers, so a car's bucket is arithmetic (`pos * B / L`) and monotonic in
position — concatenating buckets in order yields a sorted array, having only
sorted *within* buckets. Threads scatter into private buckets (no two ever
`push_back` into the same vector), then the merge switches to parallelising
over buckets so each has exactly one writer. `schedule(dynamic, 1)` on the
merge because bucket occupancy is heavily skewed under jamming.

### Bucket-count autotuning

`num_buckets_` trades a logarithmic reduction in per-bucket sort work against
costs that grow linearly in `B × threads` (clearing, merging, and the serial
flatten). The crossover depends on `n`, thread count, cache geometry, and how
jammed traffic currently is — none of which are known at compile time.

So the first few timesteps run one candidate each from `{64, 128, 256, 512,
1024}` and the fastest is kept for the rest of the run. Buckets are allocated
once at `MAX_BUCKETS` so switching never reallocates.

### Determinism

`drawCoins()` is deliberately **sequential**. The reference PRNG is an LCG with
global state, so draws must happen in car-id order to reproduce its output
exactly. Hoisting all randomness into `ss_coin_` / `dec_coin_` up front is
precisely what lets every downstream phase run in parallel.

Per-timestep flag arrays are `std::vector<char>`, not `<bool>` — `vector<bool>`
is bit-packed, so neighbouring elements would share a byte and concurrent
writes would be a genuine data race.

## Known limitations

- **Tuning window.** Candidates are sampled during the first few timesteps,
  when the road is still near its initial uniform layout. Jams emerge later and
  shift the optimum, so the chosen bucket count is fitted to free flow. One
  sample per candidate, and the timed window includes the serial `drawCoins`.
- **Indirect access dominates at large `n`.** Car ids are uncorrelated with road
  position, so `pos_[next_in_lane_[i]]` and the binary-search probes are random
  accesses into multi-megabyte arrays. `decideLaneChanges` is the hot phase at
  `n = 1e6`.
- **Serial per-timestep work.** `drawCoins()`, the AoS copy-back, and the
  `omp single` flatten inside `rebuildIndex()` are all O(n) or O(B) on one
  thread — the Amdahl ceiling on thread scaling.

## Layout

```
simulation.cc     TrafficSim — the parallel implementation
common.cc/.h      main(), input parsing, PRNG, reporting hooks
gen.py            input generator
run_bench.sh      SLURM benchmark harness
executables/      reference binaries to benchmark against
checker_cache/    cached benchmark timings
outputs/          reference debug traces
```
