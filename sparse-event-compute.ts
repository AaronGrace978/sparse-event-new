/**
 * DinoClaw / new-wave computing prototype.
 * Sparse, event-driven work scheduling plus a routed-expert working-set cache.
 * This is a discrete-event model, not a claim about physical hardware speedup.
 * Browser-compatible JavaScript with JSDoc types; valid TypeScript, no bundler.
 */

export const DEFAULT_CONFIG = Object.freeze({
  seed: 17,
  tokens: 128,
  layers: 40,
  units: 256,
  expertsPerLayer: 6,
  topK: 2,
  activation: 0.22,
  signalFloor: 0.12,
  cacheCapacity: 96,
  expertBytes: 262144,
  arrivalSpacingNs: 40,
  computeNsPerUnit: 3,
  ssdLatencyNs: 18000,
});

function configWith(overrides = {}) {
  const config = { ...DEFAULT_CONFIG, ...overrides };
  for (const key of ["tokens", "layers", "units", "expertsPerLayer", "topK", "cacheCapacity"]) {
    if (!Number.isInteger(config[key]) || config[key] < 0) {
      throw new Error(`${key} must be a non-negative integer`);
    }
  }
  if (config.tokens < 1 || config.layers < 1 || config.units < 1 || config.expertsPerLayer < 1 || config.topK < 1) {
    throw new Error("tokens, layers, units, expertsPerLayer, and topK must be positive");
  }
  if (config.topK > config.expertsPerLayer) throw new Error("topK cannot exceed expertsPerLayer");
  if (config.activation <= 0 || config.activation > 1) throw new Error("activation must be in (0, 1]");
  if (config.signalFloor < 0 || config.signalFloor > 1) throw new Error("signalFloor must be in [0, 1]");
  return config;
}

/** A deterministic router: repeated phases create a reusable working set. */
export function routeExpert(token, layer, slot, overrides = {}) {
  const config = { ...DEFAULT_CONFIG, ...overrides };
  const phase = Math.floor(token / 16);
  const mixed = Math.imul(token + 1, 5) + Math.imul(layer + 1, 7) + slot * 2 + phase;
  return ((mixed % config.expertsPerLayer) + config.expertsPerLayer) % config.expertsPerLayer;
}

/** Small deterministic generator reserved for later workload experiments. */
export function createRng(seed = DEFAULT_CONFIG.seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

/** Min-heap ordered by simulated time, then insertion sequence. */
class EventQueue {
  constructor() {
    this.items = [];
    this.sequence = 0;
  }

  get length() {
    return this.items.length;
  }

  push(event) {
    const item = { ...event, sequence: this.sequence++ };
    this.items.push(item);
    let index = this.items.length - 1;
    while (index > 0) {
      const parent = Math.floor((index - 1) / 2);
      if (this.compare(this.items[parent], item) <= 0) break;
      this.items[index] = this.items[parent];
      index = parent;
    }
    this.items[index] = item;
  }

  pop() {
    if (!this.items.length) return undefined;
    const first = this.items[0];
    const last = this.items.pop();
    if (this.items.length && last) {
      let index = 0;
      while (true) {
        const left = index * 2 + 1;
        const right = left + 1;
        if (left >= this.items.length) break;
        let child = left;
        if (right < this.items.length && this.compare(this.items[right], this.items[left]) < 0) child = right;
        if (this.compare(this.items[child], last) >= 0) break;
        this.items[index] = this.items[child];
        index = child;
      }
      this.items[index] = last;
    }
    return first;
  }

  compare(a, b) {
    return a.time - b.time || a.sequence - b.sequence;
  }
}

/** LRU working-set cache for FP4 expert chunks. */
export class ExpertCache {
  constructor(capacity, expertBytes) {
    this.capacity = capacity;
    this.expertBytes = expertBytes;
    this.clock = 0;
    this.entries = new Map();
    this.demandAccesses = 0;
    this.demandReads = 0;
    this.prefetchReads = 0;
    this.hits = 0;
    this.prefetchHits = 0;
    this.evictions = 0;
  }

  key(layer, expert) {
    return `${layer}:${expert}`;
  }

  load(key, prefetched) {
    if (this.capacity < 1) return;
    this.entries.set(key, { used: ++this.clock, prefetched });
    while (this.entries.size > this.capacity) {
      let oldestKey;
      let oldestTime = Infinity;
      for (const [candidate, entry] of this.entries) {
        if (entry.used < oldestTime) {
          oldestTime = entry.used;
          oldestKey = candidate;
        }
      }
      if (oldestKey !== undefined) {
        this.entries.delete(oldestKey);
        this.evictions++;
      }
    }
  }

  access(layer, expert) {
    const key = this.key(layer, expert);
    this.demandAccesses++;
    const entry = this.entries.get(key);
    if (entry) {
      const wasPrefetched = entry.prefetched;
      this.hits++;
      if (wasPrefetched) this.prefetchHits++;
      entry.prefetched = false;
      entry.used = ++this.clock;
      return { hit: true, prefetched: wasPrefetched };
    }
    this.demandReads++;
    this.load(key, false);
    return { hit: false, prefetched: false };
  }

  prefetch(layer, expert) {
    if (this.capacity < 1) return;
    const key = this.key(layer, expert);
    const entry = this.entries.get(key);
    if (entry) {
      entry.used = ++this.clock;
      return;
    }
    this.prefetchReads++;
    this.load(key, true);
  }

  stats() {
    const totalReads = this.demandReads + this.prefetchReads;
    return {
      demandAccesses: this.demandAccesses,
      demandReads: this.demandReads,
      prefetchReads: this.prefetchReads,
      totalReads,
      demandBytes: this.demandReads * this.expertBytes,
      prefetchBytes: this.prefetchReads * this.expertBytes,
      totalBytes: totalReads * this.expertBytes,
      hits: this.hits,
      prefetchHits: this.prefetchHits,
      evictions: this.evictions,
      hitRate: this.demandAccesses ? this.hits / this.demandAccesses : 0,
    };
  }
}

function denseBaseline(config) {
  const expertReads = config.tokens * config.layers * config.expertsPerLayer;
  const computeOps = config.tokens * config.layers * config.units * config.expertsPerLayer;
  return {
    mode: "dense-baseline",
    processedEvents: config.tokens * config.layers,
    computeOps,
    expertReads,
    totalBytes: expertReads * config.expertBytes,
    simulatedTimeNs: config.tokens * config.layers * (config.units * config.computeNsPerUnit + config.expertsPerLayer * config.ssdLatencyNs),
  };
}

/** Run the sparse event queue with optional reuse and one-step lookahead. */
export function simulateSparse(overrides = {}) {
  const config = configWith(overrides);
  const cache = new ExpertCache(config.cacheCapacity, config.expertBytes);
  const queue = new EventQueue();
  const layerEvents = Array(config.layers).fill(0);
  let processedEvents = 0;
  let droppedEvents = 0;
  let activeUnitTotal = 0;
  let computeOps = 0;
  let demandStallNs = 0;
  let lastTimeNs = 0;

  for (let token = 0; token < config.tokens; token++) {
    queue.push({ time: token * config.arrivalSpacingNs, token, layer: 0, signal: 1 });
  }

  while (queue.length) {
    const event = queue.pop();
    if (!event || event.layer >= config.layers) continue;
    processedEvents++;
    layerEvents[event.layer]++;

    // Only active units participate; inactive units do no work.
    const activeUnits = Math.max(1, Math.round(config.units * config.activation * (0.5 + event.signal * 0.5)));
    activeUnitTotal += activeUnits;
    computeOps += activeUnits * config.topK;
    let time = event.time + activeUnits * config.computeNsPerUnit;

    for (let slot = 0; slot < config.topK; slot++) {
      const expert = routeExpert(event.token, event.layer, slot, config);
      const result = cache.access(event.layer, expert);
      if (!result.hit) {
        time += config.ssdLatencyNs;
        demandStallNs += config.ssdLatencyNs;
      }
    }

    // Lookahead is background work: its bytes remain visible in the report.
    if (overrides.prefetch && event.layer + 1 < config.layers) {
      const predicted = routeExpert(event.token, event.layer + 1, 0, config);
      cache.prefetch(event.layer + 1, predicted);
    }

    const nextSignal = event.signal * (0.9 + ((event.token + event.layer) % 5) * 0.015);
    if (event.layer + 1 < config.layers && nextSignal >= config.signalFloor) {
      queue.push({ time: time + 20, token: event.token, layer: event.layer + 1, signal: nextSignal });
    } else if (event.layer + 1 < config.layers) {
      droppedEvents++;
    }
    lastTimeNs = Math.max(lastTimeNs, time);
  }

  return {
    mode: overrides.prefetch ? "sparse-predictive-cache" : config.cacheCapacity ? "sparse-lru-cache" : "sparse-no-cache",
    processedEvents,
    droppedEvents,
    averageActiveUnits: processedEvents ? activeUnitTotal / processedEvents : 0,
    computeOps,
    demandStallNs,
    simulatedTimeNs: lastTimeNs,
    layerEvents,
    ...cache.stats(),
  };
}

function percent(value) {
  return Math.round(value * 10000) / 100;
}

/** Compare dense, sparse, reuse-only, and predictive-reuse execution. */
export function runBenchmark(overrides = {}) {
  const config = configWith(overrides);
  const dense = denseBaseline(config);
  const sparse = simulateSparse({ ...config, cacheCapacity: 0, prefetch: false });
  const cached = simulateSparse({ ...config, prefetch: false });
  const predicted = simulateSparse({ ...config, prefetch: true });
  const prunedSuffixEvents = predicted.layerEvents.reduce((total, count, layer) => {
    const nextCount = predicted.layerEvents[layer + 1] ?? 0;
    return total + Math.max(0, count - nextCount) * (config.layers - layer - 1);
  }, 0);
  const checks = {
    sparseDoesLessCompute: sparse.computeOps < dense.computeOps,
    sameEventTrace: sparse.processedEvents === predicted.processedEvents,
    cacheReducesDemandReads: cached.demandReads <= sparse.demandReads,
    predictionDoesNotIncreaseDemandReads: predicted.demandReads <= cached.demandReads,
    prefetchTrafficIsCounted: predicted.totalReads === predicted.demandReads + predicted.prefetchReads,
    allEventsAccountedFor: predicted.processedEvents + prunedSuffixEvents === config.tokens * config.layers,
  };
  return {
    config,
    dense,
    sparse,
    cached,
    predicted,
    comparisons: {
      computeReductionPercent: percent(1 - predicted.computeOps / dense.computeOps),
      demandReadReductionPercent: percent(1 - predicted.demandReads / sparse.demandReads),
      denseToPredictedByteReductionPercent: percent(1 - predicted.totalBytes / dense.totalBytes),
      demandStallReductionPercent: percent(1 - predicted.demandStallNs / sparse.demandStallNs),
    },
    checks,
  };
}

/** Compact, stable summary for regression checks and future UI integration. */
export function summarizeBenchmark(report) {
  return {
    passed: Object.values(report.checks).every(Boolean),
    processedEvents: report.predicted.processedEvents,
    denseComputeOps: report.dense.computeOps,
    sparseComputeOps: report.predicted.computeOps,
    demandReadsWithoutCache: report.sparse.demandReads,
    demandReadsWithPrediction: report.predicted.demandReads,
    prefetchReads: report.predicted.prefetchReads,
    totalBytesWithPrediction: report.predicted.totalBytes,
    cacheHitRate: report.predicted.hitRate,
    comparisons: report.comparisons,
  };
}

// Node executes the benchmark directly; the browser imports the same functions.
if (typeof window === "undefined") {
  const report = runBenchmark();
  console.log(JSON.stringify({ ...report, summary: summarizeBenchmark(report) }, null, 2));
  if (Object.values(report.checks).some((passed) => !passed)) process.exitCode = 1;
}
