import { configWith } from "./config.js";
import { EventQueue } from "./event-queue.js";
import { ExpertCache } from "./expert-cache.js";
import { routeExpert } from "./routing.js";
import type { Arrival, PrefetchPolicy, Router, RunMode, RunOptions, RunResult, SimConfig } from "./types.js";

/** Simulated delay between one layer finishing and the next layer starting. */
export const LAYER_HOP_NS = 20;

interface StepEvent {
  readonly time: number;
  readonly token: number;
  readonly layer: number;
  readonly signal: number;
}

const defaultRouter: Router = (token, layer, slot, config) => routeExpert(token, layer, slot, config);

/** The prototype's workload: `config.tokens` tokens, evenly spaced, full signal. */
export function defaultArrivals(config: SimConfig): Arrival[] {
  return Array.from({ length: config.tokens }, (_, token) => ({ token, timeNs: token * config.arrivalSpacingNs, signal: 1 }));
}

/**
 * Validates arrivals and drops repeats.
 * A token enters the model once: if a token id appears more than once, the
 * earliest arrival is kept (input order breaks ties) and the rest are counted
 * as duplicates. Output keeps input order so equal times stay stable.
 */
export function normalizeArrivals(arrivals: readonly Arrival[]): { arrivals: Required<Arrival>[]; duplicates: number } {
  if (!Array.isArray(arrivals)) throw new TypeError("arrivals must be an array");
  const earliest = new Map<number, number>();
  const checked: Required<Arrival>[] = arrivals.map((arrival, index) => {
    if (arrival === null || typeof arrival !== "object") throw new TypeError(`arrival ${index} must be an object`);
    const { token, timeNs } = arrival;
    const signal = arrival.signal ?? 1;
    if (!Number.isInteger(token) || token < 0) throw new RangeError(`arrival ${index}: token must be a non-negative integer`);
    if (typeof timeNs !== "number" || !Number.isFinite(timeNs) || timeNs < 0) {
      throw new RangeError(`arrival ${index}: timeNs must be a finite non-negative number`);
    }
    if (typeof signal !== "number" || !(signal > 0 && signal <= 1)) throw new RangeError(`arrival ${index}: signal must be in (0, 1]`);
    const best = earliest.get(token);
    if (best === undefined || timeNs < (arrivals[best] as Arrival).timeNs) earliest.set(token, index);
    return { token, timeNs, signal };
  });
  const kept = checked.filter((arrival, index) => earliest.get(arrival.token) === index);
  return { arrivals: kept, duplicates: checked.length - kept.length };
}

function resolvePrefetch(prefetch: RunOptions["prefetch"]): PrefetchPolicy {
  if (prefetch === undefined || prefetch === false) return "none";
  if (prefetch === true) return "oracle";
  if (prefetch === "none" || prefetch === "oracle" || prefetch === "last-seen") return prefetch;
  throw new RangeError(`unknown prefetch policy: ${String(prefetch)}`);
}

function modeFor(dense: boolean, policy: PrefetchPolicy, cacheCapacity: number): RunMode {
  if (dense) return cacheCapacity ? "dense-lru-cache" : "dense-no-cache";
  if (policy === "oracle") return "sparse-predictive-cache";
  if (policy === "last-seen") return "sparse-last-seen-cache";
  return cacheCapacity ? "sparse-lru-cache" : "sparse-no-cache";
}

/**
 * Runs a workload through the event queue.
 *
 * Each popped event is one (token, layer) step. Its finish time is its start
 * time plus compute for its active units plus one storage latency per expert
 * miss. A surviving token re-enters the queue at the next layer. Steps from
 * different tokens may overlap in time: the model has no shared-resource
 * contention (see README limitations).
 */
export function simulate(
  arrivals: readonly Arrival[],
  overrides: Partial<SimConfig> = {},
  options: RunOptions = {},
): RunResult {
  const config = configWith(overrides);
  const router = options.router ?? defaultRouter;
  if (typeof router !== "function") throw new TypeError("router must be a function");
  const dense = options.dense === true;
  const policy = resolvePrefetch(options.prefetch);
  if (dense && policy !== "none") throw new RangeError("prefetch is not modelled for dense runs: a dense step calls every expert");

  const { arrivals: entries, duplicates } = normalizeArrivals(arrivals);
  const cache = new ExpertCache(config.cacheCapacity, config.expertBytes);
  const queue = new EventQueue<StepEvent>();
  const layerEvents: number[] = Array(config.layers).fill(0);
  const lastSeen: (number | undefined)[] = Array(config.layers).fill(undefined);
  const tokenFinishNs = new Map<number, number>();
  const expertsPerStep = dense ? config.expertsPerLayer : config.topK;

  let processedEvents = 0;
  let droppedEvents = 0;
  let prunedSteps = 0;
  let activeUnitTotal = 0;
  let computeOps = 0;
  let demandStallNs = 0;
  let lastTimeNs = 0;

  const pickExpert = (token: number, layer: number, slot: number): number => {
    if (dense) return slot;
    const expert = router(token, layer, slot, config);
    if (!Number.isInteger(expert) || expert < 0 || expert >= config.expertsPerLayer) {
      throw new RangeError(`router returned ${String(expert)} for token ${token}, layer ${layer}, slot ${slot}`);
    }
    return expert;
  };

  for (const arrival of entries) {
    queue.push({ time: arrival.timeNs, token: arrival.token, layer: 0, signal: arrival.signal });
  }

  for (let event = queue.pop(); event; event = queue.pop()) {
    const { token, layer, signal } = event;
    processedEvents++;
    layerEvents[layer]!++;

    // Only active units do work. A dense step activates every unit.
    const activeUnits = dense
      ? config.units
      : Math.max(1, Math.round(config.units * config.activation * (0.5 + signal * 0.5)));
    activeUnitTotal += activeUnits;
    computeOps += activeUnits * expertsPerStep;
    let time = event.time + activeUnits * config.computeNsPerUnit;

    for (let slot = 0; slot < expertsPerStep; slot++) {
      const expert = pickExpert(token, layer, slot);
      if (!cache.access(layer, expert).hit) {
        time += config.ssdLatencyNs;
        demandStallNs += config.ssdLatencyNs;
      }
      if (slot === 0) lastSeen[layer] = expert;
    }

    // Prefetch is background work: it adds no stall, but its reads are counted.
    if (policy !== "none" && layer + 1 < config.layers) {
      const predicted = policy === "oracle" ? pickExpert(token, layer + 1, 0) : lastSeen[layer + 1];
      if (predicted !== undefined) cache.prefetch(layer + 1, predicted);
    }

    lastTimeNs = Math.max(lastTimeNs, time);
    tokenFinishNs.set(token, time);

    if (layer + 1 >= config.layers) continue;
    const nextSignal = signal * (0.9 + ((token + layer) % 5) * 0.015);
    if (dense || nextSignal >= config.signalFloor) {
      queue.push({ time: time + LAYER_HOP_NS, token, layer: layer + 1, signal: nextSignal });
    } else {
      droppedEvents++;
      prunedSteps += config.layers - layer - 1;
    }
  }

  return {
    mode: modeFor(dense, policy, config.cacheCapacity),
    tokens: entries.length,
    duplicateArrivals: duplicates,
    processedEvents,
    droppedEvents,
    prunedSteps,
    averageActiveUnits: processedEvents ? activeUnitTotal / processedEvents : 0,
    computeOps,
    demandStallNs,
    simulatedTimeNs: lastTimeNs,
    layerEvents,
    tokenFinishNs,
    ...cache.stats(),
  };
}

/** The prototype's entry point: default workload, sparse execution. `prefetch: true` means oracle. */
export function simulateSparse(
  overrides: Partial<SimConfig> & { prefetch?: RunOptions["prefetch"]; router?: Router } = {},
): RunResult {
  const { prefetch, router, ...rest } = overrides;
  const config = configWith(rest);
  return simulate(defaultArrivals(config), config, { prefetch, router });
}

/** Dense execution of the default workload with the same queue, cache and timing rules. */
export function simulateDense(overrides: Partial<SimConfig> = {}): RunResult {
  const config = configWith(overrides);
  return simulate(defaultArrivals(config), config, { dense: true });
}
