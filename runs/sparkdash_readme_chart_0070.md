# sparkDash README-chart check — patch 0070 image, 512K context

Run on the 2× DGX Spark pair with the patch-0070 image (`tensorfold-dsv41:exl3-tp2-bb0ec9a5acc6`),
to reproduce the tables in `README.md` §Performance.

## Conditions

- Both GPUs locked to a 2200 MHz ceiling (`nvidia-smi -lgc 0,2200`), same as the README.
- Server restarted with `CONTEXT=524288` (window confirmed in the start banner).
- `scripts/local.sh` otherwise unchanged: `PARALLEL=8`, `MAX_TOKENS=12288`, drafts on,
  pool 2101248, KV shard (fetch), spill 64 GiB.
- Bifrost's path into the engine is `chronos-tls-terminator@8888` /
  `gb10-tls-terminator@8888`; both were stopped for the run, so the engine was idle
  (`connections: 0`) except for the benchmark itself.
- sparkDash `v0.1.6` (`e8df863`), decode `max_tokens=400` (its default), prefill samples 2–3.
- Benchmark run 2026-11-21, `config/bench-history.json` + `config/prefill-bench-history.json`
  under `~/repos/sparkDash/config/`.

Note: the head Spark still runs the desktop and its usual small containers, as in the
README's description of the reference run.

## Decode

Total tok/s (per-stream, TTFT in brackets). `Δ` is measured vs README.

| Row | 1 stream | 2 streams | 3 streams | 4 streams |
| --- | --- | --- | --- | --- |
| Prose, temp 0, thinking off | **66.9** (TTFT 129 ms) −17% | **107.8** total, 53.9 each (237 ms) −2.5% | **129.5** total, 43.2 each (323 ms) −3.1% | **148.1** total, 37.0 each (389 ms) −3.8% |
| Prose, temp 0.7, thinking on | **60.1** (200 ms) −6% | **92.9** total, 46.4 each (377 ms) −0.5% | **109.4** total, 36.5 each (496 ms) +1.4% | **123.0** total, 30.8 each (627 ms) +2.0% |
| Code, temp 0, thinking off | **117.8** (199 ms) −0.3% | **155.6** total, 77.8 each (287 ms) +4.2% | **162.4** total, 54.1 each (421 ms) −5.0% | **172.5** total, 43.1 each (534 ms) +3.9% |

README: 80.7 / 110.6 / 133.6 / 154.0 (prose t0), 63.9 / 93.3 / 107.8 / 120.6 (prose t0.7),
118.1 / 149.4 / 171.0 / 166.1 (code).

The only clear outlier is **1-stream prose, temp 0, thinking off**: 66.9 vs 80.7 tok/s.
It reproduced twice (66.95 and 66.9) on an idle engine, so it is not a one-off. The same
request shape at 2–4 streams lands within a few percent of the README, and 1-stream *code*
at temp 0 matches exactly (117.8 vs 118.1), so it is specific to that row, not to single-stream
throughput or to the clock lock. Likely a sparkDash prompt-catalog change since the README
numbers were taken; worth checking against the sparkDash version used for the README.

## Prefill

| Prompt tokens | 4K | 8K | 16K | 32K | 64K | 128K | 256K |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tok/s | 2,063.5 | 2,068.7 | 2,094.1 | 2,074.7 | 2,041.4 | 1,989.4 | 1,956.5 |
| vs README | −2.0% | −3.9% | −2.8% | −3.7% | −4.4% | −4.2% | −5.3% |
| TTFT | 2.17 s | 4.14 s | 8.01 s | 15.98 s | 32.29 s | 66.07 s | 134.18 s |
| README tok/s | 2,105.9 | 2,152.0 | 2,154.8 | 2,153.6 | 2,136.2 | 2,077.1 | 2,065.0 |
| README TTFT | 2.13 s | 3.99 s | 7.78 s | 15.40 s | 30.86 s | 63.28 s | 127.13 s |
| Prompt tokens counted | 4,117 | 8,211 | 16,404 | 32,787 | 65,558 | 131,094 | 262,164 |

Prompt-token counts match the README's within a couple of tokens, so the prompts are the
same shape. Prefill is uniformly 2–5% under the README, with the gap widening slightly at
context. That is consistent with a small constant overhead difference (different sparkDash
version / sample counts) rather than a regression in the engine.

## Verdict

Against the README chart, this 0070 image is within noise at 2–4 streams and within 2–5% on
prefill, with one reproducible 1-stream prose/temp-0 outlier. Nothing here looks like a
patch-0070 regression: those numbers are homogeneous-load numbers, and 0070 changes
short-vs-long request admission, which this workload does not exercise. The actual 0070
effect belongs in `tools/chronos_ab_bench.py` (see `runs/ab_0070_report.md`).
