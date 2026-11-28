import { test } from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_CONFIG,
  EventQueue,
  ExpertCache,
  configWith,
  createTopicRouter,
  defaultArrivals,
  normalizeArrivals,
  routeExpert,
  runBenchmark,
  simulate,
  simulateDense,
  simulateSparse,
  summarizeBenchmark,
} from "../src/index.js";
import type { Arrival, RunResult } from "../src/index.js";

const small = { tokens: 8, layers: 5, units: 16, cacheCapacity: 6 };

function sameTrace(a: RunResult, b: RunResult): void {
  const { tokenFinishNs: fa, ...ra } = a;
  const { tokenFinishNs: fb, ...rb } = b;
  assert.deepEqual(ra, rb);
  assert.deepEqual([...fa].sort((x, y) => x[0] - y[0]), [...fb].sort((x, y) => x[0] - y[0]));
}

// --- Regression against the original single-file prototype -----------------

test("default benchmark reproduces the prototype's numbers", () => {
  const summary = summarizeBenchmark(runBenchmark());
  assert.equal(summary.passed, true);
  assert.equal(summary.processedEvents, 3789);
  assert.equal(summary.denseComputeOps, 7864320);
  assert.equal(summary.sparseComputeOps, 304386);
  assert.equal(summary.demandReadsWithoutCache, 7578);
  assert.equal(summary.demandReadsWithPrediction, 786);
  assert.equal(summary.prefetchReads, 850);
  assert.equal(summary.totalBytesWithPrediction, 428867584);
  assert.equal(summary.comparisons.computeReductionPercent, 96.13);
  assert.equal(summary.comparisons.demandReadReductionPercent, 89.63);
});

test("legacy simulateSparse API keeps its mode names", () => {
  assert.equal(simulateSparse({ cacheCapacity: 0 }).mode, "sparse-no-cache");
  assert.equal(simulateSparse().mode, "sparse-lru-cache");
  assert.equal(simulateSparse({ prefetch: true }).mode, "sparse-predictive-cache");
  assert.equal(simulateSparse({ prefetch: "last-seen" }).mode, "sparse-last-seen-cache");
});

test("routeExpert stays in range for negative-safe modulo", () => {
  for (let token = 0; token < 64; token++) {
    for (let layer = 0; layer < 4; layer++) {
      const expert = routeExpert(token, layer, 1, { expertsPerLayer: 5 });
      assert.ok(Number.isInteger(expert) && expert >= 0 && expert < 5);
    }
  }
});

// --- Empty input --------------------------------------------------------------

test("empty arrivals produce an empty, well-formed result", () => {
  const result = simulate([], small, { prefetch: "oracle" });
  assert.equal(result.tokens, 0);
  assert.equal(result.processedEvents, 0);
  assert.equal(result.computeOps, 0);
  assert.equal(result.simulatedTimeNs, 0);
  assert.equal(result.averageActiveUnits, 0);
  assert.equal(result.hitRate, 0);
  assert.equal(result.prefetchAccuracy, 0);
  assert.deepEqual(result.layerEvents, [0, 0, 0, 0, 0]);
  assert.equal(result.tokenFinishNs.size, 0);
});

test("benchmark on empty arrivals passes its checks without dividing by zero", () => {
  const report = runBenchmark(small, { arrivals: [] });
  assert.ok(Object.values(report.checks).every(Boolean));
  for (const value of Object.values(report.comparisons)) assert.equal(value, 0);
});

// --- Duplicate events -----------------------------------------------------------

test("a token that arrives twice runs once, from its earliest arrival", () => {
  const arrivals: Arrival[] = [
    { token: 3, timeNs: 500 },
    { token: 1, timeNs: 0 },
    { token: 3, timeNs: 100 },
    { token: 3, timeNs: 100 },
  ];
  const { arrivals: kept, duplicates } = normalizeArrivals(arrivals);
  assert.equal(duplicates, 2);
  assert.deepEqual(kept.map((a) => [a.token, a.timeNs]), [[1, 0], [3, 100]]);

  const withDupes = simulate(arrivals, small);
  const clean = simulate([{ token: 1, timeNs: 0 }, { token: 3, timeNs: 100 }], small);
  assert.equal(withDupes.duplicateArrivals, 2);
  assert.equal(withDupes.tokens, 2);
  assert.equal(withDupes.processedEvents, clean.processedEvents);
  assert.equal(withDupes.demandReads, clean.demandReads);
  assert.equal(withDupes.simulatedTimeNs, clean.simulatedTimeNs);
});

test("prefetching an expert that is already cached costs no read", () => {
  const cache = new ExpertCache(4, 10);
  cache.access(0, 1);
  cache.prefetch(0, 1);
  cache.prefetch(1, 2);
  cache.prefetch(1, 2);
  const stats = cache.stats();
  assert.equal(stats.demandReads, 1);
  assert.equal(stats.prefetchReads, 1);
  assert.equal(stats.totalBytes, 20);
});

// --- Event ordering -------------------------------------------------------------

test("event queue orders by time, then by insertion order", () => {
  const queue = new EventQueue<{ time: number; id: string }>();
  const input = [
    { time: 5, id: "a" },
    { time: 1, id: "b" },
    { time: 5, id: "c" },
    { time: 0, id: "d" },
    { time: 1, id: "e" },
    { time: 5, id: "f" },
  ];
  for (const event of input) queue.push(event);
  const out: string[] = [];
  for (let event = queue.pop(); event; event = queue.pop()) out.push(event.id);
  assert.deepEqual(out, ["d", "b", "e", "a", "c", "f"]);
  assert.equal(queue.pop(), undefined);
});

test("event queue stays sorted under many random pushes", () => {
  const queue = new EventQueue<{ time: number }>();
  let x = 12345;
  for (let i = 0; i < 2000; i++) {
    x = (x * 1103515245 + 12345) % 2147483648;
    queue.push({ time: x % 97 });
  }
  let previous = -Infinity;
  let previousSequence = -1;
  for (let event = queue.pop(); event; event = queue.pop()) {
    assert.ok(event.time > previous || (event.time === previous && event.sequence > previousSequence));
    previous = event.time;
    previousSequence = event.sequence;
  }
});

test("arrival input order does not change results when times are distinct", () => {
  const config = configWith(small);
  const ordered = defaultArrivals(config);
  const shuffled = [ordered[5]!, ordered[0]!, ordered[7]!, ordered[2]!, ordered[1]!, ordered[6]!, ordered[3]!, ordered[4]!];
  sameTrace(simulate(ordered, config, { prefetch: "last-seen" }), simulate(shuffled, config, { prefetch: "last-seen" }));
});

test("each token runs its layers strictly in order and finishes after it arrives", () => {
  const arrivals = defaultArrivals(configWith(small));
  const result = simulate(arrivals, { ...small, signalFloor: 0 });
  for (const arrival of arrivals) {
    assert.ok(result.tokenFinishNs.get(arrival.token)! > arrival.timeNs);
  }
  assert.deepEqual(result.layerEvents, Array(small.layers).fill(small.tokens));
});

test("runs are deterministic", () => {
  sameTrace(simulateSparse({ prefetch: true }), simulateSparse({ prefetch: true }));
});

// --- Invalid input ---------------------------------------------------------------

test("invalid config values are rejected", () => {
  const bad: Record<string, unknown>[] = [
    { tokens: 0 },
    { layers: -1 },
    { units: 1.5 },
    { topK: 7 },
    { activation: 0 },
    { activation: 1.1 },
    { signalFloor: -0.1 },
    { cacheCapacity: -1 },
    { ssdLatencyNs: Number.NaN },
    { expertBytes: Infinity },
    { arrivalSpacingNs: "40" },
  ];
  for (const overrides of bad) {
    assert.throws(() => configWith(overrides), RangeError, JSON.stringify(overrides));
  }
  assert.throws(() => configWith(null as never), TypeError);
});

test("invalid arrivals are rejected with the offending index", () => {
  const bad: unknown[] = [
    [{ token: -1, timeNs: 0 }],
    [{ token: 1.5, timeNs: 0 }],
    [{ token: 0, timeNs: -5 }],
    [{ token: 0, timeNs: Number.NaN }],
    [{ token: 0, timeNs: 0, signal: 0 }],
    [{ token: 0, timeNs: 0, signal: 2 }],
  ];
  for (const arrivals of bad) {
    assert.throws(() => simulate(arrivals as Arrival[], small), /arrival 0/);
  }
  assert.throws(() => simulate([null] as unknown as Arrival[], small), TypeError);
  assert.throws(() => simulate("nope" as unknown as Arrival[], small), TypeError);
});

test("a router that returns an out-of-range expert is rejected", () => {
  assert.throws(() => simulate(defaultArrivals(configWith(small)), small, { router: () => 99 }), /router returned 99/);
  assert.throws(() => simulate(defaultArrivals(configWith(small)), small, { router: () => 0.5 }), /router returned 0.5/);
});

test("unknown prefetch policies and dense prefetch are rejected", () => {
  assert.throws(() => simulate([], small, { prefetch: "psychic" as never }), /unknown prefetch/);
  assert.throws(() => simulate([], small, { dense: true, prefetch: "oracle" }), /dense/);
});

test("event queue rejects non-finite times", () => {
  const queue = new EventQueue<{ time: number }>();
  assert.throws(() => queue.push({ time: Number.NaN }), RangeError);
  assert.throws(() => queue.push({ time: Infinity }), RangeError);
});

// --- Cache behaviour -----------------------------------------------------------------

test("LRU evicts the least recently used expert", () => {
  const cache = new ExpertCache(2, 1);
  cache.access(0, 0);
  cache.access(0, 1);
  cache.access(0, 0); // 0:0 is now most recent
  cache.access(0, 2); // evicts 0:1
  assert.deepEqual(cache.keys(), ["0:0", "0:2"]);
  assert.equal(cache.stats().evictions, 1);
  assert.equal(cache.access(0, 1).hit, false);
});

test("a zero-capacity cache never stores or prefetches", () => {
  const cache = new ExpertCache(0, 1);
  cache.access(0, 0);
  cache.prefetch(0, 1);
  assert.equal(cache.access(0, 0).hit, false);
  assert.equal(cache.size, 0);
  assert.equal(cache.stats().prefetchReads, 0);
});

test("a prefetch hit is counted once, then the entry is ordinary", () => {
  const cache = new ExpertCache(4, 1);
  cache.prefetch(2, 3);
  assert.deepEqual(cache.access(2, 3), { hit: true, prefetched: true });
  assert.deepEqual(cache.access(2, 3), { hit: true, prefetched: false });
  assert.equal(cache.stats().prefetchHits, 1);
  assert.equal(cache.stats().prefetchAccuracy, 1);
});

// --- Dense baseline and accounting ----------------------------------------------------

test("dense runs every step, every unit and every expert", () => {
  const result = simulateDense(small);
  const steps = small.tokens * small.layers;
  assert.equal(result.processedEvents, steps);
  assert.equal(result.prunedSteps, 0);
  assert.equal(result.computeOps, steps * small.units * DEFAULT_CONFIG.expertsPerLayer);
  assert.equal(result.demandAccesses, steps * DEFAULT_CONFIG.expertsPerLayer);
});

test("signalFloor 0 disables early exit", () => {
  const result = simulateSparse({ ...small, signalFloor: 0 });
  assert.equal(result.prunedSteps, 0);
  assert.equal(result.droppedEvents, 0);
});

test("checks hold for a randomised topic workload", () => {
  const router = createTopicRouter({ topicOf: (t) => t % 3, locality: 0.8, seed: 5 });
  const report = runBenchmark({ tokens: 60, layers: 12, cacheCapacity: 24 }, { router });
  assert.ok(Object.values(report.checks).every(Boolean), JSON.stringify(report.checks));
  assert.ok(report.lastSeen.prefetchReads > 0);
});
