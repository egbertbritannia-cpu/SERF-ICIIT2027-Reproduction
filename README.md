# Selective ELECTRA–RoBERTa Fusion | ICIIT 2027

Reproduction materials for *AI-Based Classification of Functional and Non-Functional Requirements Using Selective ELECTRA–RoBERTa Fusion* (HC0123).

## Verify the results

Use Python 3.11 or newer with its standard library. Download this repository or clone it, then run the following commands from its root in a fresh directory.

```sh
python prepare_data.py
python reproduce.py
```

The first command fetches the [pinned PROMISE_EXP CSV](https://github.com/egbertbritannia-cpu/ReqLens/blob/7889d8205370da91d759441cf75a62219298b7f3/data/exp/promise_exp.csv), restores the original CRLF line endings and verifies its SHA-256 digest. To work offline, supply the downloaded CSV with `python prepare_data.py path/to/promise_exp.csv`. The CSV retains the row order of the expanded PROMISE dataset by Lima et al.

The checker runs offline on CPU. Keep Python assertions enabled (no `-O` or `PYTHONOPTIMIZE`). A successful run prints `OFFLINE_REPRODUCTION_PASS` and verifies 150 fit identities, 1,188 non-weight artifact hashes and 552 prediction metric sets. No model download or credentials are needed.

## Locate the evidence

The checker extracts `results.zip` to `results/`. Each shard contains a protocol, jobs and per-fit directories. The project-disjoint and random settings each use three split seeds (42, 123, 2024). Each neural model uses the same three training seeds per split. The SVM has one fit per split. Nine neural fits share three test sets.

- `shard*/<fit>/split.json` gives zero-based CSV row indices, projects, label order, support and split fingerprint. Table 3 reports the test counts.
- `test.json` and `validation.json` give per-input predictions and probabilities. Match records on sample ID, not file position.
- `shard*/<kind>_<split>_routing_<train>/` contains variant predictions, validation thresholds, paired intervals, random-control scores and matched measurements.
- `code/serf_k1_suite.py` is the frozen runner for provenance. Its original planning header predates the saved runs. The checker uses its hash and does not execute it.

## Read the outputs

The checker writes four CSVs and a verification report to `reproduced/`. See `main_models.csv` and `all_model_configurations.csv` for model comparisons, `routing.csv` for Table 4 and Figure 2, and `matched_costs.csv` for Table 8. The public archive retains the reference base summary required by the checker and excludes operational logs, local paths, manuscript drafts and model weights.

On held-out projects, the fixed full rule and static fusion yield mean test Macro-F1 of 0.6228 and 0.6255. Their mean p95 latencies are 32.93 and 21.22 ms on the first 64 validation inputs per split. These are different evaluation subsets.

The checker recomputes predictive scores and routing decisions and summarizes saved timings. It does not retrain models, repeat timing measurements, regenerate random masks or resample bootstrap intervals.
