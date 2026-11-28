export type {
  Arrival,
  CacheStats,
  PrefetchPolicy,
  Router,
  RunMode,
  RunOptions,
  RunResult,
  SimConfig,
} from "./types.js";
export { DEFAULT_CONFIG, configWith } from "./config.js";
export { routeExpert, createRng, createTopicRouter, hash32 } from "./routing.js";
export type { TopicRouterOptions } from "./routing.js";
export { EventQueue } from "./event-queue.js";
export type { TimedEvent } from "./event-queue.js";
export { ExpertCache } from "./expert-cache.js";
export type { CacheAccess } from "./expert-cache.js";
export { LAYER_HOP_NS, defaultArrivals, normalizeArrivals, simulate, simulateSparse, simulateDense } from "./engine.js";
export { runBenchmark, summarizeBenchmark, reductionPercent } from "./benchmark.js";
export type { BenchmarkOptions, BenchmarkReport } from "./benchmark.js";
