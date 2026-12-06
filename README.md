# CI-REPAIR-BENCH

A benchmark for evaluating automated repair of failing CI builds under real GitHub Actions workflows. It collects real CI failure instances, applies candidate patches, and re-runs the original CI pipeline to verify correctness. A repair is successful only if the full CI workflow transitions from failure to pass.

## Table of Contents

- [Dataset](#dataset)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [One-Time Setup: Fork Repositories](#one-time-setup-fork-repositories)
- [Running the Benchmark](#running-the-benchmark)
- [Validating Ground Truth](#validating-ground-truth)
- [Rechecking CI Outcomes](#rechecking-ci-outcomes)
- [Evaluation and Analysis](#evaluation-and-analysis)
- [Running Baselines](#running-baselines)
- [Evaluation Metrics](#evaluation-metrics)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [License](#license)

---

## Dataset

| Stat | Value |
|------|-------|
| Total issues | 567 |
| Unique repositories | 145 |
| Lines added / deleted | ~82K / ~51K |
| Validation steps | 20,638 across 2,486 jobs |
| Failure types | 12 |
| Language | Python |

The main dataset lives at `dataset/lca_dataset.parquet`.

---

## Prerequisites

- **Python 3.10+**
- **Git**
- A **GitHub** account with a [personal access token](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens) (classic, with `repo` scope)
- A **Hugging Face** account with an [access token](https://huggingface.co/settings/tokens)
- *(For baselines only)* API keys for the LLM providers you want to use (OpenAI, DeepSeek, OpenRouter)

---

## Installation

### Option A — Automated setup (recommended)

```bash
git clone <repo-url>
cd CI-REPAIR-BENCH

bash setup/setup.sh
```

This creates a virtual environment, installs all dependencies, and verifies the installation.

### Option B — Manual setup

```bash
git clone <repo-url>
cd CI-REPAIR-BENCH

python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Verify the installation

```bash
source venv/bin/activate
python setup/verify_setup.py
```

---

## Configuration

You need **two** files in the repository root: a `.env` for secrets and a `config.yaml` for runtime settings.

### 1. Create `.env`

Create a file named `.env` in the project root:

```bash
# GitHub
GITHUB_USERNAME=your_github_username
GITHUB_TOKEN=your_github_personal_access_token

# Hugging Face
HF_TOKEN=your_huggingface_token

# --- Only needed for baselines ---
OPENAI_API_KEY=your_openai_api_key
DEEPSEEK_API_KEY=your_deepseek_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
```

### 2. Create `config.yaml`

```bash
cp config.example.yaml config.yaml
```

Open `config.yaml` and fill in at minimum:

| Field | What to put |
|-------|-------------|
| `username_gh` | Your GitHub username (must match `GITHUB_USERNAME` in `.env`) |
| `benchmark_owner` | The GitHub org/user that owns the benchmark repos |
| `token` | Your GitHub token, or leave blank to load from `.env` |

All other fields have sensible defaults. See `config.example.yaml` for the full list.

---

## One-Time Setup: Fork Repositories

Before running the benchmark, you must fork all benchmark repositories into your own GitHub account:

```bash
source venv/bin/activate
python setup/repo_setup.py
```

This forks each repository used in the dataset so the benchmark can push patches to your forks and trigger CI runs.

*(Optional)* Pre-sync all forks with their upstream repositories to speed up benchmark execution:

```bash
python setup/sync_all_repos_with_upstream.py
```

---

## Running the Benchmark

The benchmark pushes patches to your forked repos, triggering GitHub Actions, and then collects the CI results.

### Push patches and run CI

```bash
source venv/bin/activate
python run_benchmark.py
```

#### Command-line options

| Flag | Description |
|------|-------------|
| `--ground-truth` | Replay the original fix (sha_fail → sha_success). Do **not** use for model predictions. |
| `--validate-ground-truth` | Push the `sha_success` commit and trigger CI to verify the ground truth is correct. See [Validating Ground Truth](#validating-ground-truth). |
| `--ids ID1,ID2,...` | Run only specific dataset instance IDs (comma-separated). |
| `--resume` | Skip instances that already have results in `results/jobs_ids_*.jsonl`. |
| `--resume-missing` | *(ground-truth only)* Append only missing IDs to the push manifest. |
| `--skip-upstream-sync` | Skip fork syncing if you already ran `sync_all_repos_with_upstream.py`. |
| `--fetch-failed` | Push code **without** patches to collect baseline failure data and timing. |

#### Output files (written to the `results/` folder)

| File | Contents |
|------|----------|
| `jobs_ids_<model>.jsonl` | Job identifiers sent to GitHub |
| `jobs_results_<model>.jsonl` | CI results for each job |
| `jobs_awaiting_<model>.jsonl` | Jobs still running (normally empty when done) |
| `jobs_invalid_<model>.jsonl` | Jobs that could not be validated |

### Provide your own predictions

Your model should output a file at `results/preds.json` in this format:

```json
{
  "instance_id": {
    "predicted_files": ["path/to/file1.py", "path/to/file2.py"],
    "patch": "diff content..."
  }
}
```

Then run the benchmark without `--ground-truth` to push your patches and trigger CI.

---

## Validating Ground Truth

The ground truth in the dataset assumes that `sha_success` actually passes CI. This mode verifies that assumption by pushing the `sha_success` commit directly and checking if CI passes.

```bash
# Validate all instances
python run_benchmark.py --validate-ground-truth

# Validate specific instances
python run_benchmark.py --validate-ground-truth --ids 1,2,3

# Resume a partial validation run
python run_benchmark.py --validate-ground-truth --resume
```

Results are written to `results/jobs_results_validate_ground_truth.jsonl`. Each entry has a `conclusion` field:

| Conclusion | Meaning |
|------------|---------|
| `success` | Ground truth confirmed — `sha_success` passes CI |
| `failure` | Ground truth is unreliable — `sha_success` does not pass CI |

Instances where `sha_success` fails CI are noisy labels. You can use this data to filter the dataset to only validated instances for more reliable evaluation.

---

## Rechecking CI Outcomes

GitHub Actions can be slow. If some jobs haven't finished within the initial polling window, recheck them:

```bash
python recheck_waiting_jobs.py
```

This fetches updated CI results for any jobs still listed as awaiting, without pushing again.

---

## Evaluation and Analysis

### Run all evaluations at once

```bash
python analyze_results.py              # Standard evaluation
python analyze_results.py --detailed   # Includes 3-level breakdown (slower)
```

### Run evaluations individually

#### File localization metrics

```bash
python scripts/analysis/evaluate_file_localization.py \
  --preds results/preds.json \
  --dataset dataset/lca_dataset.parquet \
  --output results/file_localization_metrics.json
```

#### CI success rate (L1 / L3)

```bash
python scripts/analysis/calculate_success_rate.py
```

#### Unified evaluation (file localization + CI success)

```bash
python evaluate.py \
  --preds results/preds.json \
  --ci-results results/success_rate_evaluation.json
```

#### Failure type analysis — simple (which types were solved)

```bash
python scripts/analysis/evaluate_solved_failure_types.py
```

#### Failure type analysis — detailed (success/failure breakdown per type)

```bash
python scripts/analysis/evaluate_failure_type_performance.py
```

Generates publication-ready outputs in `results/paper/`: PNG charts (300 DPI), a LaTeX table, and JSON data.

#### Dataset overview

```bash
python scripts/analysis/dataset_overview.py --output results/dataset_overview.json
```

---

## Running Baselines

The project includes two baseline repair systems. Each uses a separate requirements file.

### Setup

```bash
cd baselines
pip install -r requirements-dev.txt
cd ..
```

### Baseline patch generation

```bash
python baselines/main.py \
  --model deepseek-v4-flash \
  --analyzer llm \
  --num-instances 150
```

Output: `baselines/results/<model>_<analyzer>/`

### MiniSWE-Agent pipeline

```bash
python baselines/run_miniswe_pipeline.py \
  --model deepseek-v4-flash \
  --analyzer llm \
  --mode miniswe \
  --num-instances 150
```

Output: `miniswe-agent/baselines/results/miniswe-agent_<model>_<analyzer>/`

### Available models

| Model | Provider | Context Window |
|-------|----------|---------------|
| `gpt-5-mini` | OpenAI | 400,000 |
| `gpt-5.1` | OpenAI | 400,000 |
| `gpt-4o` | OpenAI | 128,000 |
| `deepseek-v4-flash` | OpenRouter | 32,768 |
| `deepseek-chat` | DeepSeek | 128,000 |
| `deepseek-coder` | DeepSeek | 128,000 |

### Analyzer options

- `llm` — Uses an LLM to analyze CI logs and localize faults.
- `bm25` — Uses BM25 keyword matching for log analysis (no LLM API needed).

### Monitoring progress

```bash
# Check processed count
python -c "
import json
data = json.load(open('baselines/results/deepseek-v4-flash_llm/log_details.json'))
print(f'Processed: {len(data)}/150')
"

# Check generated patches
python -c "
import json
data = json.load(open('baselines/results/deepseek-v4-flash_llm/generated_patches.json'))
print(f'Patches: {len(data)}')
"
```

---

## Evaluation Metrics

### File Localization

| Metric | Description |
|--------|-------------|
| **Top-K Accuracy** (k=1,3,5,10,15) | At least one ground truth file appears in the top-K predictions |
| **Precision** | \|Predicted ∩ Ground Truth\| / \|Predicted\| |
| **Exact Match** | Predicted set exactly equals ground truth |

### CI Success

| Level | Description |
|-------|-------------|
| **Overall CI Success** | Percentage of workflows that pass after patching |
| **L1 (Step-Level)** | Of originally failed steps, percentage that now pass |
| **L3 (Workflow-Level)** | Overall workflow pass/fail status |

### Failure Type Taxonomy

The dataset classifies failures into 12 types:

1. Code Formatting
2. Linting
3. Syntax Error
4. Runtime Error
5. Test Failure
6. Assertion Error
7. Type Checking
8. Dependency Issues
9. Package Install Error
10. Configuration Error
11. Environment Error
12. Doc/Docstring

Each instance can have multiple failure types (avg: 3.38 per instance).

---

## Project Structure

```
CI-REPAIR-BENCH/
├── dataset/
│   └── lca_dataset.parquet              # Main dataset
├── benchmark/                           # Core benchmark logic
├── setup/
│   ├── setup.sh                         # Automated setup script
│   ├── repo_setup.py                    # Fork all benchmark repos
│   ├── sync_all_repos_with_upstream.py  # Sync forks with upstream
│   └── verify_setup.py                  # Verify installation
├── baselines/
│   ├── main.py                          # Baseline patch generation
│   ├── run_miniswe_pipeline.py          # MiniSWE-Agent pipeline
│   ├── BRaIn/                           # BRaIn fault localization
│   └── requirements-dev.txt             # Baseline-specific dependencies
├── scripts/analysis/
│   ├── evaluate_file_localization.py    # File localization metrics
│   ├── calculate_success_rate.py        # L1/L3 CI success evaluation
│   ├── evaluate_failure_type_performance.py  # Failure type breakdown
│   ├── evaluate_solved_failure_types.py      # Solved types summary
│   └── dataset_overview.py              # Dataset statistics
├── data_managment/
│   └── failure_type/                    # Failure classification tools
├── results/                             # All output goes here
│   └── paper/                           # Publication-ready outputs
├── run_benchmark.py                     # Push patches and trigger CI
├── recheck_waiting_jobs.py              # Re-poll incomplete CI jobs
├── analyze_results.py                   # Run all evaluations
├── evaluate.py                          # Unified evaluation script
├── config.example.yaml                  # Configuration template
├── requirements.txt                     # Python dependencies
└── .env                                 # Secrets (not committed)
```

---

## Troubleshooting

### Token limit errors

```
The sum of prompt length (42079.0) should not exceed max_num_tokens (32768)
```

**Cause:** CI logs exceed the model's context window.  
**Fix:** Use a model with a larger context, or use the `bm25` analyzer which does not hit token limits.

### Directory not found

```
[Errno 2] No such file or directory: 'baselines/changed_files/...'
```

**Fix:** Run `setup/setup.sh` or manually create the directory:

```bash
mkdir -p baselines/changed_files baselines/results baselines/repo_cloned baselines/exceptions
```

### Missing API keys

```bash
# Verify keys are loaded
python -c "
from dotenv import load_dotenv; import os; load_dotenv()
for key in ['GITHUB_TOKEN', 'HF_TOKEN', 'OPENAI_API_KEY']:
    status = 'SET' if os.getenv(key) else 'NOT SET'
    print(f'{key}: {status}')
"
```

### GitHub Actions blocked on forks

If workflows are disabled on your forks, enable them:

```bash
bash fix_actions_blocked.sh
```

---

## Citation

If you use CI-REPAIR-BENCH in your research, please cite:

```bibtex
@inproceedings{ci-repair-bench-2024,
  title={CI-REPAIR-BENCH: A Benchmark for CI/CD Failure Repair},
  author={Your Name},
  booktitle={Proceedings of...},
  year={2024}
}
```

## License

MIT License — see LICENSE file for details.

## Contributing

Contributions welcome! Please open an issue or pull request.
