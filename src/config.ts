import type { SimConfig } from "./types.js";

export const DEFAULT_CONFIG: SimConfig = Object.freeze({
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

const INTEGER_KEYS = ["seed", "tokens", "layers", "units", "expertsPerLayer", "topK", "cacheCapacity"] as const;
const POSITIVE_KEYS = ["tokens", "layers", "units", "expertsPerLayer", "topK"] as const;
const NUMBER_KEYS = ["expertBytes", "arrivalSpacingNs", "computeNsPerUnit", "ssdLatencyNs"] as const;

/**
 * Merges overrides onto the defaults and validates the result.
 * Keys that are not part of SimConfig are dropped. Throws RangeError on bad values.
 */
export function configWith(overrides: Partial<SimConfig> & Record<string, unknown> = {}): SimConfig {
  if (overrides === null || typeof overrides !== "object") {
    throw new TypeError("config overrides must be an object");
  }
  const merged: Record<string, unknown> = { ...DEFAULT_CONFIG };
  for (const key of Object.keys(DEFAULT_CONFIG)) {
    if (overrides[key] !== undefined) merged[key] = overrides[key];
  }
  const config = merged as unknown as SimConfig;

  for (const key of INTEGER_KEYS) {
    if (!Number.isInteger(config[key]) || config[key] < 0) {
      throw new RangeError(`${key} must be a non-negative integer, got ${String(config[key])}`);
    }
  }
  for (const key of POSITIVE_KEYS) {
    if (config[key] < 1) throw new RangeError(`${key} must be positive`);
  }
  for (const key of NUMBER_KEYS) {
    if (typeof config[key] !== "number" || !Number.isFinite(config[key]) || config[key] < 0) {
      throw new RangeError(`${key} must be a finite non-negative number, got ${String(config[key])}`);
    }
  }
  if (config.topK > config.expertsPerLayer) throw new RangeError("topK cannot exceed expertsPerLayer");
  if (!(config.activation > 0 && config.activation <= 1)) throw new RangeError("activation must be in (0, 1]");
  if (!(config.signalFloor >= 0 && config.signalFloor <= 1)) throw new RangeError("signalFloor must be in [0, 1]");
  return Object.freeze(config);
}
