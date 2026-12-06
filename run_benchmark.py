# ============================================================
#  run_benchmark.py — CI-Builds-Repair Benchmark Runner
# ============================================================
import os
import argparse
import json
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from benchmark import CIFixBenchmark
from benchmark.load_config import load_config
from benchmark.benchmark_functions import (
    fix_apply_generated_patch,
    fix_apply_ground_truth_patch,
    fix_validate_ground_truth,
    fix_none,
)

# ============================================================
#  Configuration
# ============================================================
parser = argparse.ArgumentParser(description="Run CI repair benchmark evaluation")
parser.add_argument(
    "--ground-truth",
    action="store_true",
    help=(
        "Reproduce the complete sha_fail-to-sha_success repository transition. "
        "Never use this mode for model predictions."
    ),
)
parser.add_argument(
    "--ids",
    help="Optional comma-separated dataset IDs; defaults to every dataset ID",
)
parser.add_argument(
    "--resume-missing",
    action="store_true",
    help=(
        "Ground-truth mode only: preserve the existing push manifest, run only "
        "dataset IDs not recorded there, and append successful pushes"
    ),
)
parser.add_argument(
    "--skip-upstream-sync",
    action="store_true",
    help=(
        "Skip upstream syncing for forked repositories. Use this if you've already "
        "run setup/sync_all_repos_with_upstream.py to pre-sync repos. "
        "This significantly speeds up benchmark execution."
    ),
)
parser.add_argument(
    "--resume",
    action="store_true",
    help=(
        "Resume benchmark by running only incomplete instances. "
        "Checks results/jobs_ids_{model}.jsonl to identify completed instances "
        "and runs only the remaining ones."
    ),
)
parser.add_argument(
    "--fetch-failed",
    action="store_true",
    help=(
        "Fetch failed instances: Push code WITHOUT applying any patches to collect "
        "baseline failure info, timing metrics (queue time, execution time), and see "
        "which instances actually fail without fixes."
    ),
)
parser.add_argument(
    "--validate-ground-truth",
    action="store_true",
    help=(
        "Validate ground truth: push the sha_success commit and trigger CI. "
        "If CI passes, the ground truth diff (sha_fail -> sha_success) is confirmed correct. "
        "If CI fails, the ground truth for that instance is unreliable."
    ),
)
args = parser.parse_args()

if args.resume_missing and not args.ground_truth:
    parser.error("--resume-missing requires --ground-truth")

# Determine model name based on mode
if args.validate_ground_truth:
    model_name = "validate_ground_truth"
elif args.fetch_failed:
    model_name = "failed-baseline"
elif args.ground_truth:
    model_name = "ground_truth"
else:
    model_name = "diff"
current_dir = os.getcwd()
config_path = os.path.join(current_dir, "config.yaml")

config = OmegaConf.load(config_path)

# Initialize benchmark object
CIBenchPython = CIFixBenchmark(model_name, config_path, skip_upstream_sync=args.skip_upstream_sync)

# ============================================================
#  CHOOSE ONE DATASET OPTION
# ============================================================

# ---------- OPTION 1: Local Dataset ----------
# Uncomment this block if you already have a dataset locally

# Locally can load dataset from base_dir/dataset
dataset_info = os.path.join(config.get("base_dir"), "dataset", "lca_dataset.parquet")

# Can load dataset from online from huggingface hub
# dataset_info = hf_hub_download(
#     repo_id="ci-benchmark-user/ci-repair-bench",
#     filename="ci_repair_dataset.parquet",
#     repo_type="dataset",
#     token=config.get("HUGGINGFACE_TOKEN"),
# )



# Load dataset once
all_ids = [row["id"] for row in CIBenchPython.get_dataset(dataset_info=dataset_info)]
requested_ids = (args.ids or os.environ.get("CIBENCH_IDS", "")).strip()
selected_ids = (
    [item.strip() for item in requested_ids.split(",") if item.strip()]
    if requested_ids
    else all_ids
)

# Filter out completed instances if --resume flag is set
if args.resume:
    jobs_file = os.path.join(config.get("out_folder"), f"jobs_ids_{model_name}.jsonl")
    if os.path.exists(jobs_file):
        completed_ids = set()
        with open(jobs_file, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        job = json.loads(line)
                        # Try different possible ID field names
                        job_id = str(job.get('id') or job.get('datapoint_id') or job.get('issue_id', ''))
                        if job_id:
                            completed_ids.add(job_id)
                    except:
                        pass

        original_count = len(selected_ids)
        selected_ids = [id for id in selected_ids if str(id) not in completed_ids]

        print(f"[RESUME] Found {len(completed_ids)} completed instances in {jobs_file}")
        print(f"[RESUME] Filtered {original_count - len(selected_ids)} completed IDs")
        print(f"[RESUME] Running {len(selected_ids)} remaining instances")

        if len(selected_ids) == 0:
            print(f"[RESUME] All instances already completed! Exiting.")
            exit(0)
    else:
        print(f"[RESUME] No existing results file found ({jobs_file}). Running all {len(selected_ids)} instances.")




# selected_ids = ["16", "17", "18", "19", "20", "35", "213", "297"]

if requested_ids:
    print(f" Running only requested dataset IDs: {', '.join(selected_ids)}")

if args.resume_missing:
    jobs_ids_file_path = os.path.join(
        config.get("out_folder"), "jobs_ids_ground_truth.jsonl"
    )
    recorded_ids = set()
    if os.path.exists(jobs_ids_file_path):
        with open(jobs_ids_file_path) as reader:
            for line_number, line in enumerate(reader, start=1):
                if not line.strip():
                    continue
                try:
                    recorded_ids.add(str(json.loads(line).get("id")))
                except (ValueError, TypeError) as exc:
                    parser.error(
                        f"Cannot safely resume: invalid JSON at "
                        f"{jobs_ids_file_path}:{line_number}: {exc}"
                    )

    selected_ids = [
        datapoint_id
        for datapoint_id in selected_ids
        if str(datapoint_id) not in recorded_ids
    ]
    print(
        f"[RESUME] Found {len(recorded_ids)} recorded pushes; "
        f"{len(selected_ids)} dataset IDs remain to push"
    )
    


selected_ids = ["44", "64", "37", "27", "11", "67", "59", "5", "26", "32", "36", "65", "33", "58", "4", "7", "47", "18", "52", "19", "62", "42", "2", "8", "3", "61", "23", "54", "45", "35", "68", "50", "75", "99", "196", "197", "570", "482", "123", "521", "100", "416", "98", "90", "382", "132", "139", "105", "180", "525", "524", "399", "169", "106", "161", "209", "113", "195", "198", "401", "125", "72", "85", "200", "510", "190", "185", "129", "124", "407", "534", "550", "569", "81", "571", "149", "380", "411", "140", "472", "530", "481", "476", "444", "546", "133", "471", "467", "404", "497", "405", "506", "477", "452", "509", "522", "450", "468", "445", "70", "131", "130", "551", "226", "249", "148", "235", "223", "228", "264", "278", "286", "275", "256", "236", "293", "281", "231", "274", "366", "290", "310", "558", "311", "260", "425", "344", "252", "253", "368", "374", "245", "316", "432", "244", "250", "265", "221", "257", "254", "289", "428", "220", "338", "320", "210", "337", "247", "327", "285", "269", "346", "358", "347", "349", "212", "329", "435", "216", "263", "243", "218", "268", "271", "262", "284", "361"]




# ---------- OPTION 2: Online Dataset ----------
# Uncomment this block if you want to fetch dataset from an online source (e.g., Hugging Face)
# dataset_info = "JetBrains-Research/lca-ci-builds-repair"  # or any other dataset name/id

# ============================================================
#  Run the Benchmark
# ============================================================
print(" Starting benchmark evaluation...")

# Select the appropriate fix function based on mode
if args.validate_ground_truth:
    fix_function = fix_validate_ground_truth
    print(" [VALIDATE MODE] Pushing sha_success commits to validate ground truth")
elif args.fetch_failed:
    fix_function = fix_none
    print(" [FETCH-FAILED MODE] Pushing code WITHOUT patches to collect baseline metrics")
elif args.ground_truth:
    fix_function = fix_apply_ground_truth_patch
else:
    fix_function = fix_apply_generated_patch

CIBenchPython.eval_dataset(
    fix_repo_function=fix_function,
    dataset_info=dataset_info,
    num_dp=None,           # Limit number of datapoints (optional)
    ids_list=selected_ids,         # Provide specific IDs if needed
    force_download=False,  # Set True to re-download from online
    resume=args.resume_missing or args.resume,  # Support both ground-truth and normal resume
)

# ============================================================
#  Get and Analyze Results
# ============================================================
CIBenchPython.get_results()

# ============================================================
#  Generate Timing Report
# ============================================================
print("\n" + "="*80)
print(" GENERATING TIMING REPORT")
print("="*80)

try:
    exec(open("generate_timing_report.py").read())
except FileNotFoundError:
    print("⚠ generate_timing_report.py not found, skipping timing analysis")
except Exception as e:
    print(f"⚠ Could not generate timing report: {e}")

# ============================================================
#  Evaluate Jobs (Optional)
# ============================================================
# job_ids_file = "examples/jobs_ids.jsonl"
# job_results = CIBenchPython.eval_jobs(
#     job_ids_file=job_ids_file,
#     result_filename="jobs_results_test.jsonl",
# )

# ============================================================
#  Analyze Existing Results (Optional)
# ============================================================
# job_results_file = "examples/jobs_results.jsonl"
# CIBenchPython.analyze_results(jobs_results_file=job_results_file)

# ============================================================
#  End of Script
# ============================================================
pass
