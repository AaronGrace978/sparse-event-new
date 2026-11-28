import type { CacheStats } from "./types.js";

export interface CacheAccess {
  readonly hit: boolean;
  /** True when the hit was on an entry a prefetch loaded and nothing had used yet. */
  readonly prefetched: boolean;
}

/**
 * LRU working-set cache for expert weights, keyed by (layer, expert).
 * A Map keeps entries in recency order: touching an entry moves it to the end,
 * and the first entry is always the least recently used.
 */
export class ExpertCache {
  readonly capacity: number;
  readonly expertBytes: number;
  private readonly entries = new Map<string, { prefetched: boolean }>();
  private demandAccesses = 0;
  private demandReads = 0;
  private prefetchReads = 0;
  private hits = 0;
  private prefetchHits = 0;
  private evictions = 0;

  constructor(capacity: number, expertBytes: number) {
    if (!Number.isInteger(capacity) || capacity < 0) throw new RangeError("capacity must be a non-negative integer");
    if (!Number.isFinite(expertBytes) || expertBytes < 0) throw new RangeError("expertBytes must be a finite non-negative number");
    this.capacity = capacity;
    this.expertBytes = expertBytes;
  }

  get size(): number {
    return this.entries.size;
  }

  has(layer: number, expert: number): boolean {
    return this.entries.has(key(layer, expert));
  }

  /** Keys from least to most recently used. */
  keys(): string[] {
    return [...this.entries.keys()];
  }

  /** A demand access: the step needs this expert now. A miss is a demand read. */
  access(layer: number, expert: number): CacheAccess {
    const k = key(layer, expert);
    this.demandAccesses++;
    const entry = this.entries.get(k);
    if (entry) {
      const wasPrefetched = entry.prefetched;
      this.hits++;
      if (wasPrefetched) this.prefetchHits++;
      this.touch(k, false);
      return { hit: true, prefetched: wasPrefetched };
    }
    this.demandReads++;
    this.load(k, false);
    return { hit: false, prefetched: false };
  }

  /** A background load. Already-cached experts are refreshed without a read. */
  prefetch(layer: number, expert: number): void {
    if (this.capacity < 1) return;
    const k = key(layer, expert);
    const entry = this.entries.get(k);
    if (entry) {
      this.touch(k, entry.prefetched);
      return;
    }
    this.prefetchReads++;
    this.load(k, true);
  }

  stats(): CacheStats {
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
      prefetchAccuracy: this.prefetchReads ? this.prefetchHits / this.prefetchReads : 0,
    };
  }

  private touch(k: string, prefetched: boolean): void {
    this.entries.delete(k);
    this.entries.set(k, { prefetched });
  }

  private load(k: string, prefetched: boolean): void {
    if (this.capacity < 1) return;
    this.entries.set(k, { prefetched });
    while (this.entries.size > this.capacity) {
      const oldest = this.entries.keys().next().value as string;
      this.entries.delete(oldest);
      this.evictions++;
    }
  }
}

function key(layer: number, expert: number): string {
  return `${layer}:${expert}`;
}
