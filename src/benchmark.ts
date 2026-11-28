import { configWith } from "./config.js";
import { defaultArrivals, simulate } from "./engine.js";
import type { Arrival, Router, RunResult, SimConfig } from "./types.js";

export interface BenchmarkOptions {
  /** Defaults to the evenly spaced workload from the config. */
  readonly arrivals?: readonly Arrival[];
  readonly router?: Router;
}

export interface BenchmarkReport {
  readonly config: SimConfig;
  /** Every unit, every expert, no early exit, no cache. */
  readonly dense: RunResult;
  /** Dense with the same cache as the sparse runs: the fair byte baseline. */
  readonly denseCached: RunResult;
  readonly sparse: RunResult;
  readonly cached: RunResult;
  /** Oracle prefetch: an upper bound, not achievable without knowing the router. */
  readonly predicted: RunResult;
  /** Prefetch from information the system already has. */
  readonly lastSeen: RunResult;
  readonly comparisons: {
    readonly computeReductionPercent: number;
    readonly demandReadReductionPercent: number;
    readonly denseToPredictedByteReductionPercent: number;
    readonly denseCachedToPredictedByteReductionPercent: number;
    readonly denseCachedToLastSeenByteReductionPercent: number;
    readonly demandStallReductionPercent: number;
    readonly lastSeenDemandReadReductionPercent: number;
  };
  readonly checks: Record<string, boolean>;
}

/** 1 - part / whole, as a percentage with two decimals. 0 when whole is 0. */
export function reductionPercent(part: number, whole: number): number {
  if (!whole) return 0;
  return Math.round((1 - part / whole) * 10000) / 100;
}

/** Runs the same workload in every mode and checks that the accounting holds together. */
export function runBenchmark(overrides: Partial<SimConfig> = {}, options: BenchmarkOptions = {}): BenchmarkReport {
  const config = configWith(overrides as Partial<SimConfig> & Record<string, unknown>);
  const arrivals = options.arrivals ?? defaultArrivals(config);
  const router = options.router;
  const noCache = { ...config, cacheCapacity: 0 };

  const dense = simulate(arrivals, noCache, { dense: true });
  const denseCached = simulate(arrivals, config, { dense: true });
  const sparse = simulate(arrivals, noCache, { router });
  const cached = simulate(arrivals, config, { router });
  const predicted = simulate(arrivals, config, { router, prefetch: "oracle" });
  const lastSeen = simulate(arrivals, config, { router, prefetch: "last-seen" });

  const steps = predicted.tokens * config.layers;
  const checks = {
    sparseDoesLessCompute: predicted.tokens === 0 || sparse.computeOps < dense.computeOps,
    denseRunsEveryStep: dense.processedEvents === steps && dense.prunedSteps === 0,
    sameEventTrace: [cached, predicted, lastSeen].every((run) => run.processedEvents === sparse.processedEvents),
    cacheReducesDemandReads: cached.demandReads <= sparse.demandReads,
    predictionDoesNotIncreaseDemandReads: predicted.demandReads <= cached.demandReads,
    prefetchTrafficIsCounted: [predicted, lastSeen].every((run) => run.totalReads === run.demandReads + run.prefetchReads),
    allEventsAccountedFor: [sparse, cached, predicted, lastSeen].every((run) => run.processedEvents + run.prunedSteps === steps),
  };

  return {
    config,
    dense,
    denseCached,
    sparse,
    cached,
    predicted,
    lastSeen,
    comparisons: {
      computeReductionPercent: reductionPercent(predicted.computeOps, dense.computeOps),
      demandReadReductionPercent: reductionPercent(predicted.demandReads, sparse.demandReads),
      denseToPredictedByteReductionPercent: reductionPercent(predicted.totalBytes, dense.totalBytes),
      denseCachedToPredictedByteReductionPercent: reductionPercent(predicted.totalBytes, denseCached.totalBytes),
      denseCachedToLastSeenByteReductionPercent: reductionPercent(lastSeen.totalBytes, denseCached.totalBytes),
      demandStallReductionPercent: reductionPercent(predicted.demandStallNs, sparse.demandStallNs),
      lastSeenDemandReadReductionPercent: reductionPercent(lastSeen.demandReads, sparse.demandReads),
    },
    checks,
  };
}

/** Compact, stable summary for regression checks and UI integration. */
export function summarizeBenchmark(report: BenchmarkReport) {
  return {
    passed: Object.values(report.checks).every(Boolean),
    processedEvents: report.predicted.processedEvents,
    prunedSteps: report.predicted.prunedSteps,
    denseComputeOps: report.dense.computeOps,
    sparseComputeOps: report.predicted.computeOps,
    demandReadsWithoutCache: report.sparse.demandReads,
    demandReadsWithCache: report.cached.demandReads,
    demandReadsWithPrediction: report.predicted.demandReads,
    demandReadsWithLastSeen: report.lastSeen.demandReads,
    prefetchReads: report.predicted.prefetchReads,
    totalBytesWithPrediction: report.predicted.totalBytes,
    cacheHitRate: report.predicted.hitRate,
    lastSeenPrefetchAccuracy: report.lastSeen.prefetchAccuracy,
    comparisons: report.comparisons,
  };
}
