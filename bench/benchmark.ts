/**
 * Repeatable benchmark.
 *
 * Part 1 reports simulated counts for the default workload in every mode. These
 * are deterministic outputs of the model, identical on every machine.
 * Part 2 sweeps cache size with and without early exit.
 * Part 3 measures this JavaScript engine's own wall-clock time on this machine,
 * sparse against dense, on the same workload.
 */
import { performance } from "node:perf_hooks";
import { cpus } from "node:os";
import { DEFAULT_CONFIG, configWith, defaultArrivals, runBenchmark, simulate, summarizeBenchmark } from "../src/index.js";
import type { RunOptions, RunResult, SimConfig } from "../src/index.js";

const num = (value: number) => value.toLocaleString("en-US");
const pct = (value: number) => `${(value * 100).toFixed(1)}%`;

// --- Part 1: default workload ----------------------------------------------------
const report = runBenchmark();
console.log("Part 1. Default workload, simulated counts (deterministic)");
console.log(`config: ${JSON.stringify(report.config)}\n`);
console.log("mode                       steps   pruned   compute ops   demand rd  prefetch rd  hit rate  pf acc    MB read  sim time");
const rows: [string, RunResult][] = [
  ["dense, no cache", report.dense],
  ["dense, LRU cache", report.denseCached],
  ["sparse, no cache", report.sparse],
  ["sparse, LRU cache", report.cached],
  ["sparse, last-seen prefetch", report.lastSeen],
  ["sparse, oracle prefetch*", report.predicted],
];
for (const [name, run] of rows) {
  console.log(
    [
      name.padEnd(26),
      num(run.processedEvents).padStart(6),
      num(run.prunedSteps).padStart(8),
      num(run.computeOps).padStart(13),
      num(run.demandReads).padStart(11),
      num(run.prefetchReads).padStart(12),
      pct(run.hitRate).padStart(9),
      (run.prefetchReads ? pct(run.prefetchAccuracy) : "-").padStart(7),
      (run.totalBytes / 1e6).toFixed(1).padStart(10),
      `${(run.simulatedTimeNs / 1e6).toFixed(3)} ms`.padStart(10),
    ].join(" "),
  );
}
console.log("* oracle = perfect foresight of the router. Upper bound only.\n");
console.log("comparisons:", JSON.stringify(report.comparisons, null, 2));
console.log("checks:", JSON.stringify(report.checks));

// --- Part 2: sweep -----------------------------------------------------------------
console.log("\nPart 2. Cache size sweep (demand reads; sparse with last-seen prefetch vs LRU only)");
console.log("cache   early exit on: LRU / last-seen   early exit off: LRU / last-seen   dense+LRU");
for (const cacheCapacity of [0, 24, 48, 96, 160, 240]) {
  const on = runBenchmark({ cacheCapacity });
  const off = runBenchmark({ cacheCapacity, signalFloor: 0 });
  console.log(
    `${String(cacheCapacity).padStart(5)}   ${num(on.cached.demandReads).padStart(13)} / ${num(on.lastSeen.demandReads).padEnd(14)}` +
      `${num(off.cached.demandReads).padStart(17)} / ${num(off.lastSeen.demandReads).padEnd(14)}${num(on.denseCached.demandReads).padStart(9)}`,
  );
}

// --- Part 3: wall clock ---------------------------------------------------------------
const ITERATIONS = 30;
const WARMUP = 5;
function timeRun(config: SimConfig, options: RunOptions): { medianMs: number; minMs: number } {
  const arrivals = defaultArrivals(config);
  const samples: number[] = [];
  for (let i = 0; i < WARMUP + ITERATIONS; i++) {
    const start = performance.now();
    simulate(arrivals, config, options);
    const elapsed = performance.now() - start;
    if (i >= WARMUP) samples.push(elapsed);
  }
  samples.sort((a, b) => a - b);
  return { medianMs: samples[Math.floor(samples.length / 2)]!, minMs: samples[0]! };
}

console.log(`\nPart 3. Host wall-clock of this engine (${ITERATIONS} runs after ${WARMUP} warm-up, Node ${process.version}, ${cpus()[0]?.model ?? "unknown CPU"})`);
console.log("workload                         mode                    median ms   min ms");
const workloads: [string, Partial<SimConfig>][] = [
  ["default (128 tok x 40 layers)", {}],
  ["large (1024 tok x 64 layers)", { tokens: 1024, layers: 64, cacheCapacity: 192 }],
];
for (const [label, overrides] of workloads) {
  const config = configWith({ ...DEFAULT_CONFIG, ...overrides });
  const modes: [string, RunOptions][] = [
    ["dense, LRU cache", { dense: true }],
    ["sparse, LRU cache", {}],
    ["sparse, last-seen prefetch", { prefetch: "last-seen" }],
  ];
  for (const [name, options] of modes) {
    const { medianMs, minMs } = timeRun(config, options);
    console.log(`${label.padEnd(32)} ${name.padEnd(26)} ${medianMs.toFixed(3).padStart(8)} ${minMs.toFixed(3).padStart(8)}`);
  }
}

const summary = summarizeBenchmark(report);
if (!summary.passed) {
  console.error("Benchmark checks failed");
  process.exitCode = 1;
}
