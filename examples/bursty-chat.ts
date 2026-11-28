/**
 * Example: a bursty chat workload.
 *
 * Three conversation turns arrive as bursts of tokens. Each turn has a topic,
 * and tokens on the same topic tend to route to the same experts (80% of the
 * time; otherwise a random expert). The turns switch topic, so the cache has to
 * refill at every switch. The example runs the same workload in every mode and
 * prints what each one did.
 */
import { createTopicRouter, configWith, runBenchmark } from "../src/index.js";
import type { Arrival, RunResult } from "../src/index.js";

const config = configWith({
  layers: 24,
  units: 512,
  expertsPerLayer: 8,
  topK: 2,
  cacheCapacity: 64,
  signalFloor: 0.2,
});

// Turn 1: 48 tokens on topic 0. Turn 2: 32 tokens on topic 1. Turn 3: 64 tokens back on topic 0.
const turns = [
  { topic: 0, tokens: 48, startNs: 0 },
  { topic: 1, tokens: 32, startNs: 600_000 },
  { topic: 0, tokens: 64, startNs: 1_200_000 },
];

const arrivals: Arrival[] = [];
const turnOf = new Map<number, number>();
const topicOf = new Map<number, number>();
let next = 0;
turns.forEach((turn, index) => {
  for (let i = 0; i < turn.tokens; i++) {
    const token = next++;
    arrivals.push({ token, timeNs: turn.startNs + i * 250, signal: 1 - (i % 4) * 0.05 });
    turnOf.set(token, index);
    topicOf.set(token, turn.topic);
  }
});

const router = createTopicRouter({ topicOf: (token) => topicOf.get(token) ?? 0, locality: 0.8, seed: 2026 });
const report = runBenchmark(config, { arrivals, router });

const runs: [string, RunResult][] = [
  ["dense, no cache", report.dense],
  ["dense, LRU cache", report.denseCached],
  ["sparse, no cache", report.sparse],
  ["sparse, LRU cache", report.cached],
  ["sparse, last-seen prefetch", report.lastSeen],
  ["sparse, oracle prefetch*", report.predicted],
];

const num = (value: number) => value.toLocaleString("en-US");
const pct = (value: number) => `${(value * 100).toFixed(1)}%`;
const us = (ns: number) => `${(ns / 1000).toFixed(1)} µs`;

console.log(`Workload: ${arrivals.length} tokens in ${turns.length} turns, ${config.layers} layers, ${config.expertsPerLayer} experts/layer, top-${config.topK}, cache ${config.cacheCapacity} experts\n`);

console.log("mode                         steps   compute ops   demand rd  prefetch rd  hit rate  pf acc   MB read   stall/token   finish");
for (const [name, run] of runs) {
  console.log(
    [
      name.padEnd(26),
      num(run.processedEvents).padStart(7),
      num(run.computeOps).padStart(13),
      num(run.demandReads).padStart(11),
      num(run.prefetchReads).padStart(12),
      pct(run.hitRate).padStart(9),
      (run.prefetchReads ? pct(run.prefetchAccuracy) : "-").padStart(7),
      (run.totalBytes / 1e6).toFixed(1).padStart(9),
      us(run.demandStallNs / Math.max(1, run.tokens)).padStart(13),
      us(run.simulatedTimeNs).padStart(10),
    ].join(" "),
  );
}
console.log("* oracle prefetch reads the router's answer ahead of time: an upper bound, not a real policy.\n");

// Per-turn latency for the realistic sparse policy.
console.log("Per-turn token latency, sparse + last-seen prefetch (arrival to last layer):");
const arrivalTime = new Map(arrivals.map((a) => [a.token, a.timeNs]));
turns.forEach((turn, index) => {
  const latencies = [...report.lastSeen.tokenFinishNs]
    .filter(([token]) => turnOf.get(token) === index)
    .map(([token, finish]) => finish - arrivalTime.get(token)!)
    .sort((a, b) => a - b);
  const at = (q: number) => latencies[Math.min(latencies.length - 1, Math.floor(q * latencies.length))]!;
  console.log(`  turn ${index + 1} (topic ${turn.topic}, ${turn.tokens} tokens): p50 ${us(at(0.5))}, p95 ${us(at(0.95))}`);
});

// Early exit: how many tokens are still running at each layer.
console.log("\nTokens still active per layer (sparse early exit):");
const maxCount = Math.max(...report.lastSeen.layerEvents);
report.lastSeen.layerEvents.forEach((count, layer) => {
  const bar = "#".repeat(Math.round((count / maxCount) * 40));
  console.log(`  L${String(layer).padStart(2, "0")} ${bar.padEnd(40)} ${count}`);
});
console.log(`\nSteps skipped by early exit: ${num(report.lastSeen.prunedSteps)} of ${num(arrivals.length * config.layers)}`);

const failed = Object.entries(report.checks).filter(([, ok]) => !ok);
console.log(failed.length ? `Checks FAILED: ${failed.map(([name]) => name).join(", ")}` : "All accounting checks passed.");
if (failed.length) process.exitCode = 1;
