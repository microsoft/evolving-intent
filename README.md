# Evolving Intent for SWE-bench Verified

This branch is the SWE-only experimental track of Microsoft's official
[`evolving-intent`](https://github.com/microsoft/evolving-intent) baseline for
the paper *LLMs Get Lost in Evolving User Intent* ([arXiv:2607.20734](https://arxiv.org/abs/2607.20734)).
The fork preserves the paper's SWE construction, situated user simulation,
mini-swe-agent runner, and Docker evaluation protocol while removing unrelated
math, SQL, and search domains.

## Research target

The experiment measures whether an SWE agent follows the user's **currently
active software intent** as requirements are revealed, revised, superseded, or
reactivated. The official fully-specified and evolving-history conditions are
the baseline. The extension compares them with future-blind intent-state
representations at the checkpoint before the final user turn.

See [`evaluation/SWE_README.md`](evaluation/SWE_README.md) for conditions,
leakage controls, runner arguments, and scoring details.

## Reproduce the canonical 50-instance run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

export OPENAI_API_KEY='...'
export OPENAI_BASE_URL='https://api.qingyuntop.top/v1'
export EVOLVING_INTENT_ALLOWED_MODEL='gpt-5.4-mini'

bash intent_construction/scripts/swe_bench_verified.sh gpt-5.4-mini 8 2 42
bash evaluation/scripts/prepull_swe_images.sh
bash evaluation/scripts/run_swe.sh
```

The construction script filters the Hugging Face SWE-bench Verified split to
the 50 IDs in
`intent_construction/eval_indices/swe_bench_verified_task_ids.json` **before**
any model call. This avoids constructing the other 450 instances.

## Repository map

- `intent_construction/`: SWE issue decomposition, counterfactual intent
  revisions, same-repository bug pairing, and precursor generation.
- `situated_simulation/`: evolving-intent turn scheduling and user simulation.
- `evaluation/runners/run_swe_mini_agent.py`: mini-swe-agent execution.
- `evaluation/common/swe_harness.py`: official SWE-bench Docker scoring.
- `evaluation/scripts/`: image preparation and reproducible run scripts.
- `tests/`: model-lock and focused-pipeline regression tests.

## Model and leakage constraints

- Every request and returned model ID is locked to `gpt-5.4-mini`.
- The agent never receives the gold patch or private evaluation tests.
- Construction and evaluation outputs are generated artifacts and remain
  excluded from source control; run manifests and aggregate results are
  committed separately for auditability.

The upstream `main` branch remains unchanged as a provenance reference. All
SWE-focused work lives on `swe-intent-state-experiments`.

## License

The upstream project is released under the [MIT License](LICENSE).
