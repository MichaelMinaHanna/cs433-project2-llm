# Final data preparation — math_30

We selected `math_30` for the final model: 70% FineWeb and 30% FineMath target intake. The team reports average scores after longer RL of approximately 25 for math_20, 28.5 for math_30 and 24.5 for math_40 across two runs each. These are team-reported results, pending verification against the evaluation outputs and checkpoint ledgers. Run-to-run variation was substantial, and one math_30 run benefited from unusually strong arithmetic performance. The team chose math_30 because it had the highest reported average after RL, while recognizing that two runs do not establish statistical significance.

The final config builds the canonical four FineWeb shards and 15 FineMath shards. The extra math shards increase the available variety for a longer run. About 0.7 passes through FineMath is a rough planning estimate, not a measured epoch. Prepared token supply and loader epochs still need to be measured on SCITAS. The four FineWeb shards are the team's current choice, with reuse also to be measured.

## Prepare data on SCITAS

Use a **new, empty** scratch directory as `NANOCHAT_BASE_DIR`, shared by the preparation and training jobs. Choose a path that does not already exist. The scratch quota, temporary space, network access, CPU job limits and retention need to be confirmed for the cluster allocation. The official builder replaces an existing prepared source directory if its spec differs. In particular, rebuilding `finemath` with 15 shards in the old cache can replace the five-shard data. The V2 `tinygsm` name uses a 100,000-document cap and could similarly replace the original build.

The final config restores the official baseline `tinygsm` definition with its 21,000-document cap, alongside the baseline GSM8K, MBPP and SmolTalk definitions. It excludes optional CodeParrot, MetaMathQA and Magicoder builds. The V2 config remains available for the earlier experiments. A new cache protects both old variants and their manifests. Do not use `--force` on an existing experiment cache.

From the repository root, in the project environment and an approved SCITAS CPU job, use a new path in the first line:

```bash
export NANOCHAT_BASE_DIR=/path/to/new/final-cache
# Confirm this is the intended new, empty location before proceeding.
python -m scripts.prepare_data --config configs/data/project2_final_15.json
python -m scripts.tok_train
python -m scripts.prepare_data --rl
python -B -m scripts.report_mixture_data --base-dir "$NANOCHAT_BASE_DIR" --sample-docs 32
```

The data command builds both pretraining sources and all four SFT sources in the final config. `--rl` separately prepares the fixed RL problems, independently of the SFT cap. The tokenizer command trains the official fixed tokenizer without options from the canonical FineWeb build. A previously built official tokenizer may be reused only after verifying that it is the intended fixed tokenizer and matches the canonical source and run provenance. The smoke-test tokenizer is incompatible with the final recipe.

The reporting command uses the project environment, existing prepared files and tokenizer. Its 32-document sample is only a rough estimate and reads selected Parquet row groups. Increase the sample on cluster CPU if the result is near the expected intake. Retain preparation logs and manifests with source counts, removals, specifications and fingerprints. Check for successful completion and compare the `tinygsm` manifest with the original baseline build before calling the SFT data identical. URL ordering, data or pipeline changes can affect fingerprints.

## Training and budget checks

Use `--mixture configs/mixtures/math_30.json` with the official pretraining script. It selects the prepared `fineweb` and `finemath` sources at 0.7 and 0.3 intake targets. Use `--mixture 'gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1'` for standard SFT. Save unique checkpoint tags, exact commands, logs and ledgers. The SFT stage normally loads the pretraining optimizer; use the same GPU count or deliberately set `--load-optimizer 0` and document that change.

At 7,000 steps, d12 with batch 512 and context 1,024 processes 3,670,016,000 token slots and costs approximately 2.840e18 pretraining FLOPs. The budget planner estimates 3.449e16 for 85 SFT steps. With an illustrative **50 million math plus 50 million code RL tokens**, it estimates 1.045e17 for RL and 2.979e18 total. This leaves only about 2.1e16 below the 3e18 limit. The 1.35 RL multiplier is an estimate and actual rollout costs and token overshoot can differ. The reported 5e7 RL tokens still needs clarification as a total or per-domain figure. The final step count depends on the chosen allocation and a safety margin. Check the actual checkpoint ledger after every stage. The 85-step SFT figure is a baseline measurement, not a guarantee.

For a local planner estimate using the illustrative allocation, run:

```bash
python -m scripts.plan_budget --depth 12 --pretrain-tokens 3670016000 --sft-steps 85 --rl-math-tokens 5e7 --rl-code-tokens 5e7
```

Once a base checkpoint exists, report its saved metadata with:

```bash
python -B -m scripts.report_mixture_data --base-dir "$NANOCHAT_BASE_DIR" --checkpoint "$NANOCHAT_BASE_DIR/base_checkpoints/<tag>/meta_<step>.json"
```

Replace the placeholders with the actual tag and six-digit step. Saved intake proportions and epochs describe rank zero in multi-GPU runs. They count buffered and prefetched tokens before packing and cropping, so they do not give exact post-packing exposure. Monitor per-source epochs in the training log and record when each source wraps.

## Reproducibility and submission checks

The canonical `fineweb` source is used for both tokenizer training and pretraining, so the base-training ledger records its fingerprint. Check that the packaged `data_manifest.json` contains the matching FineWeb and FineMath manifests and that each SFT and RL source in the checkpoint lineage is present. Compare fingerprints with the builds used for training and investigate any packaging warning. Record the source specs, prepared counts, filtering and decontamination removals, token-supply estimate and method, mixture targets, observed intake and its scope, source epochs, SFT recipe, RL allocations, data-selection FLOPs, checkpoint lineage and stage budgets in the Data Card and report.

The final submission requires a reproducible experiment runner, a checkpoint with its tokenizer and compute ledger, a data manifest and a completed Data Card. The data config and command interfaces have been checked locally. The SCITAS data build and final training remain pending, as do the final FLOP check, runner reproduction, Data Card completion and packaged-submission evaluation.
