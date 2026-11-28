/**
 * Core types for the sparse-event model.
 *
 * The model: tokens flow through a stack of layers. Each (token, layer) step is
 * one event. A step activates only part of the layer's units and calls only
 * `topK` of the layer's experts. Expert weights live on slow storage (an SSD);
 * a small working-set cache keeps recently used experts in fast memory, and an
 * optional prefetcher loads the next layer's expert ahead of time.
 *
 * Everything is simulated time in nanoseconds. Nothing here measures hardware.
 */

export interface SimConfig {
  /** Seed for any randomised workload built on this config. */
  readonly seed: number;
  /** Number of tokens in the default, evenly spaced workload. */
  readonly tokens: number;
  readonly layers: number;
  /** Units (neurons) per layer step when fully dense. */
  readonly units: number;
  readonly expertsPerLayer: number;
  /** Experts each sparse step calls. */
  readonly topK: number;
  /** Fraction of units active for a full-strength signal, in (0, 1]. */
  readonly activation: number;
  /** A token stops when its signal drops below this, in [0, 1]. 0 disables early exit. */
  readonly signalFloor: number;
  /** Experts the working-set cache holds. 0 disables the cache. */
  readonly cacheCapacity: number;
  /** Size of one expert's weights, for byte accounting. */
  readonly expertBytes: number;
  /** Gap between token arrivals in the default workload. */
  readonly arrivalSpacingNs: number;
  /** Simulated compute cost of one active unit. */
  readonly computeNsPerUnit: number;
  /** Simulated latency of one demand read from slow storage. */
  readonly ssdLatencyNs: number;
}

/** Picks which expert a token uses at a layer. `slot` runs from 0 to topK - 1. */
export type Router = (token: number, layer: number, slot: number, config: SimConfig) => number;

/** One token entering layer 0. */
export interface Arrival {
  /** Non-negative integer token id. Routers see this id. */
  readonly token: number;
  /** Arrival time in simulated nanoseconds, finite and >= 0. */
  readonly timeNs: number;
  /** Starting signal strength in (0, 1]. Defaults to 1. */
  readonly signal?: number;
}

/**
 * How next-layer experts are fetched ahead of time.
 * - `none`: no prefetch.
 * - `oracle`: asks the router itself. This is perfect foresight and an upper
 *   bound, not something real hardware can do.
 * - `last-seen`: predicts that a layer's next expert is the one it used most
 *   recently. It only uses information the system already has.
 */
export type PrefetchPolicy = "none" | "oracle" | "last-seen";

/** How a run executes, separate from the workload's shape. */
export interface RunOptions {
  /** Defaults to the deterministic phase router `routeExpert`. */
  readonly router?: Router;
  /** Defaults to `none`. `true` is kept for the prototype's API and means `oracle`. */
  readonly prefetch?: PrefetchPolicy | boolean;
  /**
   * Dense execution of the same workload: every unit active, every expert
   * called, no early exit. Uses the same queue, cache and timing rules.
   */
  readonly dense?: boolean;
}

export interface CacheStats {
  readonly demandAccesses: number;
  readonly demandReads: number;
  readonly prefetchReads: number;
  readonly totalReads: number;
  readonly demandBytes: number;
  readonly prefetchBytes: number;
  readonly totalBytes: number;
  readonly hits: number;
  /** Demand hits on an entry that a prefetch loaded and nothing had used yet. */
  readonly prefetchHits: number;
  readonly evictions: number;
  readonly hitRate: number;
  /** prefetchHits / prefetchReads: how many prefetched experts were used. */
  readonly prefetchAccuracy: number;
}

export type RunMode =
  | "dense-no-cache"
  | "dense-lru-cache"
  | "sparse-no-cache"
  | "sparse-lru-cache"
  | "sparse-predictive-cache"
  | "sparse-last-seen-cache";

export interface RunResult extends CacheStats {
  readonly mode: RunMode;
  /** Distinct tokens that entered the run. */
  readonly tokens: number;
  /** Arrivals ignored because their token had already arrived. */
  readonly duplicateArrivals: number;
  /** (token, layer) steps executed. */
  readonly processedEvents: number;
  /** Tokens that stopped early because their signal fell below the floor. */
  readonly droppedEvents: number;
  /** Layer steps skipped by early exit. processedEvents + prunedSteps = tokens * layers. */
  readonly prunedSteps: number;
  readonly averageActiveUnits: number;
  /** Active units times experts called, summed over all steps. */
  readonly computeOps: number;
  /** Total time steps spent waiting on demand reads. */
  readonly demandStallNs: number;
  /** Time the last step finished. 0 for an empty run. */
  readonly simulatedTimeNs: number;
  /** Steps executed at each layer. */
  readonly layerEvents: readonly number[];
  /** Finish time of each token, keyed by token id. */
  readonly tokenFinishNs: ReadonlyMap<number, number>;
}
