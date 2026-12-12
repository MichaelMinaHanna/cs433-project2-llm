# Data experiments and handoff — December 2026

## Evidence and priorities

We trained two pretraining/SFT runs per mixture at approximately 35% of the budget. The reported validation scores are 4.98 and 8.14 for baseline, 7.59 and 9.15 for math_20, and 7.31 and 7.11 for code_20. We also tested RL. The reported scores are 11.76 and 11.49 for baseline + RL, and 18.00 and 16.68 for math_20 + RL. These numbers and the per-question analyses are pending independent verification against the outputs, checkpoints, exact commands, seeds, and ledgers. Two runs do not establish statistical significance. We will compare paired questions and training variation.

| Experiment | Starting point | Change | Interpretation |
|---|---|---|---|
| Completed control and domain comparisons | Scratch | baseline, math_20, code_20 at reported equal budget | Pretraining mixture comparison with fixed SFT, verify exact recipes |
| SFT control | Existing identical base checkpoint | baseline SFT | Reference for new SFT tests |
| Code SFT | Same base checkpoint | add Magicoder | Changes SFT source and total steps unless capped |
| Math and code SFT | Same base checkpoint | add Magicoder and MetaMathQA | Changes multiple SFT sources, requires matched-compute comparison |
| math_30, math_40 | Scratch | pretraining target weights | Compare against math_20 at same tokens, model, SFT and RL |
| math_code_20 | Scratch | math and code targets | Optional; changes two sources versus baseline |
| Final candidate | Scratch | selected recipe and larger budget | Changes training length and potentially SFT/RL; report separately from controlled ablations |

Update, December 12: the team selected math_30 for the final run after the reported longer-RL comparisons. See [final data preparation](final_data_preparation.md) for the current handoff. The earlier proposed comparisons remain below as the historical plan. Collect the ledgers and per-item results for verification. Freeze the final recipe in time to rebuild, package, check fingerprints, and submit by December 17 at 16:00, as reported by the team.

## Team responsibilities

- Michael handles data preparation, dataset configuration, experimental design, data analysis and the Data Card.
- Rex handles GPU infrastructure, model training, checkpoints and the compute budget.
- Tarek handles evaluation, benchmark comparisons, error analysis and visualizations.

## Sources and SFT

Use configs/data/project2_domain_sources_v2.json. It retains canonical FineWeb (four shards), FineMath (five) and CodeParrot (four), GSM8K, MBPP and SmolTalk, increases TinyGSM's train cap from 21,000 to 100,000, and adds catalog entries metamathqa and magicoder. The catalog describes TinyGSM's first shard as about 700,000 rows before cleaning, MetaMathQA as a GSM8K-derived subset and Magicoder as Python instructions. Actual retained counts are pending. Preparation builds conversations through the official pipeline. A prepared source is used in SFT only when named in --mixture.

SFT uses CLI source:epochs entries, not the pretraining JSON mixture schema. Candidate strings:

- Control with the original built 21,000-document TinyGSM source: `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`.
- Add code: `gsm8k:4,mbpp:8,tinygsm:0.21,smoltalk:1,magicoder:0.1`.
- Add code and math: `gsm8k:4,mbpp:8,tinygsm:0.21,smoltalk:1,magicoder:0.1,metamathqa:0.1`.

The latter two assume the new TinyGSM build has exactly 100,000 retained train examples: 0.21 selects its first 21,000 shuffled examples. Verify fingerprints and contents before treating this as identical to the old build. 0.1 of each new source selects the first 10% of its prepared, shuffled training conversations. These additions alter conversation counts, packing, schedule length, and FLOPs. For isolation compare the baseline and additions using the same new TinyGSM build and `tinygsm:0.21`, identical base checkpoint, batch and sequence settings, and the same feasible `--num-iterations` cap. The cap only shortens SFT and cannot extend a mixture. Check that every mixture lasts the chosen number of steps, and compare actual ledger FLOPs. At d12, batch 512 and context 1024, each additional step costs approximately 4.06e14 FLOPs. Quality and coverage under a fixed step cap may vary with mixture ordering and packing.

For training, preserve existing prepared artifacts and checkpoints. A changed spec for an existing source name triggers a rebuild, replacing its prepared directory. Use a separate NANOCHAT_BASE_DIR for the new data build, or archive/retain the old manifests and checkpoints and verify fingerprints. Prepare the new config on cluster scratch with `python -m scripts.prepare_data --config configs/data/project2_domain_sources_v2.json`, then run the fixed `python -m scripts.tok_train`. To compare SFT, use `python -m scripts.chat_sft --model-tag <existing-base-tag> --output-tag <unique-tag> --mixture '<candidate>' --num-iterations <matched-steps> --save-every 25`. The original base checkpoint and optimizer shards must be accessible in the selected cache, with the same GPU count or a deliberate `--load-optimizer 0` applied consistently. Verify tokenizer identity and manifests before running. Use `--mixture configs/mixtures/math_30.json` or `math_40.json` in base_train for new pretraining runs, with the same d12, 2520 steps, batch 512, context 1024, and baseline SFT for the equal-compute comparison. `math_code_20.json` is lower priority. Record commands, checkpoint lineage, data fingerprints, epoch logs, actual steps, GPU time and ledgers.

For evaluation, assess each final checkpoint using the unchanged official solver and full validation suite. Save per-item JSONL, all four subset accuracies and family/overall scores. Compare gained and lost questions with the same base checkpoint for SFT tests, inspect code formatting and tests for mbpp_easy, and compare SFT-to-RL gains and run-to-run consistency. Clearly label reported versus verified results and preserve the checkpoint selection rule.

The commands above are proposed cluster commands. They still need validation against the actual cluster environment, source manifests and existing checkpoints.

## Data supply and final budget

The official tokenizer needs the source named fineweb with exactly four shards. `num_shards` selects the first N input files, so an additional FineWeb source with more shards overlaps the canonical source. One possible extra-supply design uses a separately named source such as `fineweb_full` with a larger shard count as the only FineWeb pretraining source, while retaining canonical `fineweb` for tokenizer training. These aliases overlap, so mixing them would repeat shared documents. This design is unresolved and must not be used for final training until its provenance is resolved. The selected URL ordering and source fingerprint must be recorded and checked for reproducibility. FineMath can be built under its normal source name with more shards in a separate cache. Example planning counts are 8 FineWeb shards and 12 FineMath shards, provisional until actual prepared token counts and disk limits are measured.

**Open issue for the final recipe:** The tokenizer checks the canonical `fineweb` manifest, but the base-training ledger records only pretraining mixture sources. The packager collects source manifests from that ledger. If canonical `fineweb` is used only for the tokenizer and no training stage records it, the generated data manifest and card omit that source. The current three V2 mixtures include canonical `fineweb`, so their base ledgers record it. Before a larger-alias final run, ask the course staff how to record and package the tokenizer source compliantly. Possible directions to confirm include explicitly documenting and supplying its manifest or using a course-approved ledger approach. Do not alter protected files or assume either direction is accepted. Preserve the canonical manifest and fingerprint in the meantime.

The d12 estimate is 773,849,088 FLOPs per training token. Reserving baseline SFT (3.45e16) and an illustrative RL allocation (2.1e16) leaves about 2.9445e18 FLOPs, or 3.805B pretraining token slots, about 7,257 steps at 512 x 1024 tokens. This assumes the reported RL cost, and the planned final run must use its actual RL allocation and ledger, with headroom below 3e18. Under an illustrative 35% overall cropping rate, incoming text would be about 5.85B tokens. A 70/30 target implies about 4.10B FineWeb and 1.76B FineMath incoming tokens; 60/40 implies 3.51B and 2.34B. These are estimates, not post-packing source counts. FineWeb is roughly 0.7B raw tokens per shard and FineMath roughly 10B over 64 shards, assuming uniform shard sizes. Domain-dependent cropping, removed documents, shard variation and tokenizer differences make prepared measurements essential. CodeParrot shard token counts remain unknown. A full-budget run can use the planner and actual ledger to refine these values.

Use `python -B -m scripts.report_mixture_data --base-dir <cache> --checkpoint <base-meta.json> --sample-docs 32` on cluster CPU for manifest counts, fingerprints, rank-zero intake counters, epochs and a sampled token estimate. Sample uncertainty may be substantial; increase the sample or perform a streaming count if near a supply threshold. The loader cycles automatically. Some reuse may be acceptable, but heavy repeated exposure can reduce diversity and overfit. Monitor per-source epoch counts and compare validation results. Intake counters include prefetched text before cropping and are rank-local.

## Draft Data Card and report

- Sources and purpose: FineWeb general text and fixed tokenizer, FineMath math exposition, CodeParrot Python, GSM8K math conversations, MBPP Python tasks, TinyGSM program-of-thought, MetaMathQA GSM8K-derived math and Magicoder Python instructions, SmolTalk chat. The final card should document sources used by the submitted model, including the canonical FineWeb tokenizer source. Check that the generated lineage includes the tokenizer source when pretraining uses a different FineWeb alias.
- Config, shard counts, caps, exact mixtures, checkpoint and revision: pending final selection. Prepared train/validation counts, token estimates, source fingerprints, removals and epochs: pending cluster manifests and logs.
- Processing: official formatting, empty removal, within-source exact deduplication, mandatory overlap removal against released evaluation problems and seeded held-out splits. Cross-source duplicates and semantic contamination may remain. Staff check hidden-suite overlap.
- Selection compute: no model-based filter is planned, expected C_data = 0; verify manifest values. No new training examples are generated.
- Report outline: research question and hypotheses; catalog, tokenizer and source processing; controlled equal-compute pretraining ablation and SFT comparison; per-subset and paired results with variability; repetition, contamination and selection limitations; final recipe, lineage, reproducibility and full compute table. Fill all numerical results from verified artifacts.
