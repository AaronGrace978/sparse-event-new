import { DEFAULT_CONFIG } from "./config.js";
import type { Router, SimConfig } from "./types.js";

/**
 * The prototype's deterministic router. Tokens are grouped into phases of 16,
 * so routing repeats within a phase and creates a reusable working set.
 */
export function routeExpert(token: number, layer: number, slot: number, overrides: Partial<SimConfig> = {}): number {
  const experts = overrides.expertsPerLayer ?? DEFAULT_CONFIG.expertsPerLayer;
  const phase = Math.floor(token / 16);
  const mixed = Math.imul(token + 1, 5) + Math.imul(layer + 1, 7) + slot * 2 + phase;
  return ((mixed % experts) + experts) % experts;
}

/** Small deterministic LCG. Returns values in [0, 1). */
export function createRng(seed: number = DEFAULT_CONFIG.seed): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

/** 32-bit integer hash, used to make per-(token, layer) choices reproducible in any order. */
export function hash32(...values: number[]): number {
  let h = 0x811c9dc5;
  for (const value of values) {
    h = Math.imul(h ^ (value | 0), 0x01000193);
    h ^= h >>> 15;
    h = Math.imul(h, 0x2c1b3c6d);
    h ^= h >>> 12;
  }
  return h >>> 0;
}

export interface TopicRouterOptions {
  /** Maps a token id to a topic id. Tokens that share a topic share popular experts. */
  readonly topicOf: (token: number) => number;
  /** Probability a step uses its topic's preferred expert for that layer and slot. */
  readonly locality: number;
  readonly seed?: number;
}

/**
 * A router with topic locality: each (topic, layer, slot) has a preferred expert
 * that is chosen with probability `locality`; otherwise a uniformly random
 * expert is chosen. Choices are hashed, so they do not depend on event order.
 */
export function createTopicRouter(options: TopicRouterOptions): Router {
  const { topicOf, locality } = options;
  const seed = options.seed ?? DEFAULT_CONFIG.seed;
  if (!(locality >= 0 && locality <= 1)) throw new RangeError("locality must be in [0, 1]");
  return (token, layer, slot, config) => {
    const topic = topicOf(token);
    const experts = config.expertsPerLayer;
    const roll = hash32(seed, token, layer, slot, 1) / 4294967296;
    if (roll < locality) return hash32(seed, topic, layer, slot, 2) % experts;
    return hash32(seed, token, layer, slot, 3) % experts;
  };
}
