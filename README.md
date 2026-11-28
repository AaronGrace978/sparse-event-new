# sparse-event

A discrete-event model of **sparse, routed-expert execution** with a **working-set cache** and **prefetch**.

It answers one question: if a mixture-of-experts model keeps its expert weights on slow storage (an SSD) and only a small working set in fast memory, how much compute, storage traffic and waiting does sparse execution save compared with running the same workload densely?

> This is a model, not a hardware measurement. Every "time" in the simulation is simulated nanoseconds from the config. The only real timings in this repository are the engine's own wall-clock times in benchmark Part 3.

## Concept

- **Events.** Each token passes through a stack of layers. One *(token, layer)* step is one event in a time-ordered queue. When a step finishes, the token is queued for the next layer.
- **Sparse activation.** A step activates only `activation` of the layer's units (scaled by the token's signal), and calls only `topK` of `expertsPerLayer` experts. The dense baseline activates every unit and calls every expert.
- **Early exit.** A token's signal decays from layer to layer. Once it drops below `signalFloor`, the token stops and its remaining layer steps are skipped (counted as `prunedSteps`). Set `signalFloor: 0` to turn this off. In a real model, skipping layers changes the output; this model only counts the work saved.
- **Working-set cache.** An LRU cache holds `cacheCapacity` experts in fast memory. A miss is a demand read from storage and stalls the step for `ssdLatencyNs`.
- **Prefetch.** While a token runs layer *L*, the engine can load a guess for layer *L+1* in the background. Prefetches add no stall, but every prefetch read is counted in the byte totals.
  - `last-seen` guesses that layer *L+1* will use the expert it used most recently. It only uses information a real system already has.
  - `oracle` asks the router for the true answer. That is perfect foresight, so treat it as an upper bound, not as a policy.

## Architecture

```
src/
  types.ts         SimConfig, Arrival, Router, RunOptions, RunResult, CacheStats
  config.ts        DEFAULT_CONFIG and configWith(): merge and validate
  routing.ts       routeExpert (the prototype's phase router), createTopicRouter, createRng, hash32
  event-queue.ts   EventQueue: min-heap by time, ties broken by insertion order
  expert-cache.ts  ExpertCache: O(1) LRU with demand/prefetch accounting
  engine.ts        simulate(), simulateSparse(), simulateDense(), arrival validation
  benchmark.ts     runBenchmark(), summarizeBenchmark(): every mode on one workload, plus checks
  index.ts         public exports
test/engine.test.ts      node:test suite (23 tests)
examples/bursty-chat.ts  three-turn chat workload with topic switches
bench/benchmark.ts       repeatable benchmark: modes, cache sweep, wall-clock
```

`src/` uses no Node APIs, so it runs in a browser too. The test, example and benchmark use Node.

### Input rules

| Case | Behaviour |
|---|---|
| Empty arrivals | Valid. Every count is 0, `simulatedTimeNs` is 0, ratios are 0 (no division by zero). |
| Duplicate token | A token enters once. The earliest arrival is kept (input order breaks ties); the rest are counted in `duplicateArrivals`. |
| Ordering | Events run by time, then by insertion order, so equal-time events are deterministic. Arrival input order does not matter when times differ. |
| Invalid config | `RangeError` naming the field: non-integers, negatives, NaN/Infinity, `topK > expertsPerLayer`, `activation` outside (0, 1], `signalFloor` outside [0, 1]. |
| Invalid arrival | `RangeError`/`TypeError` naming the arrival index: negative or fractional token, negative or non-finite time, signal outside (0, 1]. |
| Bad router output | `RangeError` if a router returns anything but an integer expert index in range. |
| Dense + prefetch | Rejected: a dense step already calls every expert. |

## Usage

Requires Node 18 or newer.

```bash
npm install
```

```bash
npm run build
```

```bash
npm test
```

```bash
npm run example
```

```bash
npm run bench
```

```ts
import { simulate, runBenchmark, createTopicRouter, defaultArrivals, configWith } from "sparse-event";

const config = configWith({ layers: 24, cacheCapacity: 64 });
const result = simulate(defaultArrivals(config), config, { prefetch: "last-seen" });
console.log(result.demandReads, result.hitRate, result.prefetchAccuracy);

const router = createTopicRouter({ topicOf: (token) => token % 3, locality: 0.8 });
const report = runBenchmark(config, { router });
```

The prototype's API still works: `simulateSparse({ prefetch: true })`, `runBenchmark()`, `summarizeBenchmark()`, `routeExpert`, `createRng`, `ExpertCache`, `DEFAULT_CONFIG`. On the default config, it gives the same numbers the original single file did (a test checks this).

## Measured results

From `npm run bench` on Node v22.23.5, Intel Xeon @ 2.10GHz. Parts 1 and 2 are deterministic simulated counts and come out the same on any machine. Part 3 is real wall-clock time and depends on the machine.

### Part 1: default workload (128 tokens × 40 layers, 6 experts, top-2, cache 96)

| Mode | Steps | Compute ops | Demand reads | Prefetch reads | Hit rate | Prefetch accuracy | MB read | Sim time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense, no cache | 5,120 | 7,864,320 | 30,720 | 0 | 0.0% | - | 8,053.1 | 4.357 ms |
| dense, LRU cache | 5,120 | 7,864,320 | 4,104 | 0 | 86.6% | - | 1,075.8 | 2.624 ms |
| sparse, no cache | 3,789 | 304,386 | 7,578 | 0 | 0.0% | - | 1,986.5 | 1.089 ms |
| sparse, LRU cache | 3,789 | 304,386 | 1,686 | 0 | 77.8% | - | 442.0 | 0.886 ms |
| sparse, last-seen prefetch | 3,789 | 304,386 | 1,428 | 213 | 81.2% | 72.3% | 430.2 | 0.400 ms |
| sparse, oracle prefetch (upper bound) | 3,789 | 304,386 | 786 | 850 | 89.6% | 82.2% | 428.9 | 0.475 ms |

What that means:

- **Compute:** sparse does 96.1% fewer compute ops than dense. About a quarter of the skipped steps come from early exit (1,331 of 5,120 steps pruned); the rest comes from partial activation and top-2 routing.
- **Bytes against a fair baseline:** the prototype's headline "94.7% fewer bytes" compares against dense *with no cache*. Against dense with the same 96-expert cache, sparse + prefetch reads **60.1% fewer bytes**.
- **Realistic prefetch:** last-seen prefetch cuts demand reads by 15% against LRU alone (1,686 → 1,428), with 72% of its prefetches used. The oracle gets to 786, so a better predictor still has room to gain.
- **Sim time is makespan:** it is the moment the slowest token finishes, so it can rank modes differently from total stall time. Last-seen shows a shorter makespan than the oracle here despite having more demand reads. Use `demandStallNs` and `demandReads` to compare modes.

### Part 2: cache-size sweep (demand reads)

| Cache | Early exit on: LRU / last-seen | Early exit off: LRU / last-seen | Dense + LRU |
|---:|---:|---:|---:|
| 0 | 7,578 / 7,578 | 10,240 / 10,240 | 30,720 |
| 24 | 5,127 / 4,900 | 7,589 / 7,425 | 21,162 |
| 48 | 3,604 / 3,275 | 5,913 / 5,148 | 4,704 |
| 96 | 1,686 / 1,428 | 3,897 / 3,019 | 4,104 |
| 160 | 374 / 319 | 701 / **1,049** | 2,814 |
| 240 | 180 / 180 | 240 / 240 | 240 |

At cache 160 with early exit off, last-seen prefetch makes demand reads *worse* than LRU alone: wrong guesses evict experts that were about to be used. Prefetch is not free. At 240 the whole model fits in the cache, so only the first read of each expert happens.

### Part 3: engine wall-clock (median of 30 runs after 5 warm-up)

| Workload | Mode | Median ms | Min ms |
|---|---|---:|---:|
| 128 tok × 40 layers | dense, LRU cache | 4.824 | 4.400 |
| 128 tok × 40 layers | sparse, LRU cache | 2.023 | 1.799 |
| 128 tok × 40 layers | sparse, last-seen prefetch | 2.718 | 2.430 |
| 1024 tok × 64 layers | dense, LRU cache | 79.349 | 74.053 |
| 1024 tok × 64 layers | sparse, LRU cache | 14.890 | 14.279 |
| 1024 tok × 64 layers | sparse, last-seen prefetch | 21.398 | 19.930 |

These are the time it takes to run the *simulator*, which does bookkeeping, not real tensor math. They show the event-driven engine skips work it doesn't need to do. They say nothing about how fast a real model would run.

## Current limitations

- **No resource contention.** Steps from different tokens overlap freely, and storage reads run in parallel without limit. A real SSD and a real GPU are shared queues. This flatters every mode's simulated time, especially the no-cache ones.
- **Synthetic workloads.** The default router is a fixed arithmetic pattern that repeats in phases of 16 tokens; the topic router is hashed randomness with tunable locality. Neither comes from a real model. Real routing traces would change every number above.
- **Early exit is not free in reality.** Skipping layers changes a real model's output. This model counts the saved work but not the quality cost.
- **Prefetch only guesses slot 0** of the next layer, and only one layer ahead.
- **Fixed costs.** Compute per unit, storage latency and the 20 ns layer hop are constants. There is no bandwidth model, no batching and no compute/IO overlap inside a step.
- **LRU only.** No other eviction policies (LFU, ARC, Belady's optimal) yet.

## Next steps

1. Load real routing traces from an open MoE model and replay them.
2. Model the SSD and compute as shared queues with bandwidth limits.
3. Add eviction policies, including Belady's optimal as a ceiling.
4. Predict more than slot 0 and more than one layer ahead, and measure the pollution cost.
