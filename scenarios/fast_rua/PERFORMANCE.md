# Measuring closed-loop behavior

The model engine in this report is vLLM. The host experiments measure changes in the controller and scheduling under that engine. They establish no native FlashRT kernel or model performance.

## Historical comparison

These data come from an earlier controlled sweep. Live12 is the predecessor of the code in this example. The current code changes KV capacity, pressure handling and scheduling. Its end-to-end success rate and speedup have not been estimated.

Single RTX 5090, Fast-RUA-27B-Real mixed NVFP4/FP8/BF16, Qwen3.8-27B-DFlash2 with seven draft tokens, FP8 KV, 16,384-token limit. The physics clock runs at 20 Hz, including time spent waiting for the model. The limit was 12 turns, 512 output tokens per main request and 150 seconds per episode. Each policy ran the same 36 task/seed combinations five times. The 20 dynamic starts shift the object 55 mm at tick 13 or 75 mm at tick 15. The 16 static starts include four tasks previously reported separately. The set was used in development.

| Policy | Success | Rate | Mean | p50 | p95 | Dynamic | Static |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash2 turn-based adapter | 151/180 | 83.89% | 22.57 s | 22.2 s | 33.2 s | 86/100 | 65/80 |
| Live4 | 152/180 | 84.44% | 17.81 s | 16.9 s | 25.4 s | 83/100 | 69/80 |
| Live12 | 163/180 | 90.56% | 17.19 s | 16.1 s | 24.3 s | 96/100 | 67/80 |

Times use the harness's episode seconds, including setup, action execution, model waits and unsuccessful episodes. Service startup, compilation and warm-up are excluded. Controller errors count as failures. Runs with an unhealthy segmentation service were quarantined and the affected service group was rerun for that start and repeat. The DFlash2 row uses a local adaptation of the upstream turn-based policy with the same timing instrumentation and quantized target. It is a system comparison, with different scheduling, prompts and cache settings. It cannot isolate any single kernel.

### Matched successes

Match by task, seed and repeat. For each pair of policies keep only trials where both succeeded. Compute `100 × (1 − sum(candidate seconds) / sum(baseline seconds))`. Conditioning on success changes the trial set and can hide regressions. Read this together with the full table.

| Comparison | Shared | Baseline | Live12 | Time saved |
| --- | ---: | ---: | ---: | ---: |
| DFlash2 | 143 | 21.00 s | 16.55 s | 21.19% |
| Live4 | 142 | 16.83 s | 16.41 s | 2.50% |

Resampling the 18 task identities with replacement, keeping seeds and repeats together, gives a descriptive 95% interval of 18.36% to 23.69% for time saved against the DFlash2 adapter and −0.87% to 6.17% against Live4 (10,000 draws). A consistent speedup over Live4 is unresolved. Live12 succeeded on 32, 32, 33, 34 and 32 of 36 starts in the five rounds.

### Earlier KV capacity probe

Three selected dynamic starts with prior cache pressure were run five times per configuration. The reference ran first. A 256 MiB increase in the KV allocation was paired with a 256 MiB reduction in the soft free-memory thresholds. The hard 340 MiB admission floor stayed fixed. Handoffs rose from 0 to 13. Success changed from 14/15 to 15/15. On 14 matched successes the time fell from 18.479 to 17.314 seconds (6.30%). This small selected sample and fixed run order provide no general speedup guarantee. Those 30 trials are excluded from the 540 rows above.

## Reproduce the numbers without a GPU

The three-start result depends heavily on `libero_object_t0` at seed 17. Excluding this start leaves nine shared successes totaling 153.4 s before and 154.8 s after the change. The latter took 0.91% longer.

Run `python scenarios/fast_rua/evidence/summarize.py` from the Nexus root. [Historical rows](evidence/history.csv) and [capacity probe](evidence/capacity.csv) include the pairing keys and raw episode outcomes. The script checks for duplicate and incomplete pairs. p95 uses nearest rank.

## Measuring a local checkout

Keep one service pair warm for multiple episodes if measuring latency. Exclude cold start from episode comparisons and record time from launch separately for operational planning. Use the same starts and limits for each policy. Start with a single episode. Check the original verdict, SAM3 health, model trace and simulator ticks before scaling up. Failures and service interruptions should be reported separately.
