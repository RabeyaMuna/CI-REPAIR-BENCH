import json
import os
import time
from typing import Optional, List
from dotenv import load_dotenv
import pandas as pd
from datasets import load_dataset
from omegaconf import OmegaConf
from tqdm import tqdm
from typing import List
from .fast_fail_detail import finalize_after_last_poll, _read_jsonl
from .benchmark_utils import read_jsonl, save_jsonl
from .benchmark_functions import get_results, process_datapoint

load_dotenv()

def filter_files(directory, files):
    return [file for file in files if file != "meta_info.json"]

def filter_by_id(example, ids):
    return example['id'] in ids

class CIFixBenchmark:
    def __init__(self, model_name, config_path, skip_upstream_sync=False):

        self.dataset_id = "ci-benchmark-user/ci-repair-bench"

        # Loads a YAML/JSON configuration file using OmegaConf, a part of the Hydra library.
        self.config = OmegaConf.load(config_path)
        benchmark_owner = self.config.get("benchmark_owner")

        if not "test_username" in self.config:
            self.config.test_username = self.config.username_gh

        language = self.config.language

        self.credentials = {
            "username": self.config.username_gh,
            "token": os.environ.get("GITHUB_TOKEN"),
            "model": model_name,
        }

        os.makedirs(self.config.out_folder, exist_ok=True)
        os.makedirs(self.config.repos_folder, exist_ok=True)
        OmegaConf.update(
            self.config, "benchmark_owner", benchmark_owner, force_add=True
        )

        if hasattr(self.config, "data_cache_dir"):
            self.cache_dir = self.config.data_cache_dir
        else:
            self.cache_dir = None
        self.model_name = model_name
        self.skip_upstream_sync = skip_upstream_sync

    def get_dataset(
        self,
        dataset_info: Optional[str] = None,
        num_dp: Optional[int] = None,
        force_download: bool = False,
    ):
        """
        Load dataset dynamically:
        - If dataset_info points to a valid local path → load locally.
        - If dataset_info is an online dataset name → fetch online.
        - If None → load default online dataset.
        """

        if dataset_info:
            # Case 1: Local file or directory
            if os.path.exists(dataset_info) and os.path.isfile(dataset_info):
                print(f"Loading local dataset from: {dataset_info}")
                df = pd.read_parquet(dataset_info)
                self.dataset = pd.DataFrame(df).to_dict(orient="records")

            # Case 2: Online dataset
            else:
                print(f" Fetching online dataset: {dataset_info}")
                self.dataset = load_dataset(
                    dataset_info,
                    cache_dir=self.cache_dir,
                    download_mode="force_redownload" if force_download else None,
                    split="test",
                )

        return self.dataset

    def run_dataset(self, fix_repo_function, test_dataset=None, resume=False):
        if test_dataset is None:
            test_dataset = self.dataset
        jobs_ids_file_path = os.path.join(
            self.config.out_folder, f"jobs_ids_{self.model_name}.jsonl"
        )

        # A resumed run must never erase the pushes recorded by an earlier run.
        # self.jobs_ids intentionally contains only jobs created by this run so
        # eval_jobs does not re-poll every historical job.
        existing_jobs = _read_jsonl(jobs_ids_file_path) if resume else []
        existing_ids = {str(job.get("id")) for job in existing_jobs}
        self.jobs_ids = []
        file_mode = "a" if resume else "w"

        if resume:
            print(
                f"[RESUME] Preserving {len(existing_jobs)} existing push records "
                f"in {jobs_ids_file_path}"
            )

        with open(jobs_ids_file_path, file_mode) as writer:
            for datapoint in tqdm(test_dataset):
                datapoint_id = str(datapoint.get("id"))
                if datapoint_id in existing_ids:
                    print(f"[RESUME] ID {datapoint_id}: already pushed; skipping")
                    continue

                job_identificator = process_datapoint(
                    datapoint, fix_repo_function, self.config, self.credentials,
                    skip_upstream_sync=self.skip_upstream_sync
                )

                if job_identificator is None:
                    continue
                self.jobs_ids.append(job_identificator)
                # Serialize fully before writing so interruption during JSON
                # encoding cannot leave a truncated JSONL record.
                writer.write(json.dumps(job_identificator) + "\n")
                writer.flush()
                existing_ids.add(datapoint_id)
                
        return self.jobs_ids

    def eval_jobs(
        self,
        jobs_ids=None,
        job_ids_file=None,
        result_filename=None,
        append_results=False,
    ):
        """
        Evaluate all submitted jobs by polling all GitHub Actions results periodically.
        Fetches all jobs each cycle but includes delay and rate-limit protection
        to avoid exceeding GitHub’s 5000 req/hour limit.
        """

        WAIT_INTERVAL = 900       # 10 minutes between polling cycles
        MAX_ATTEMPTS = 25        # total 2-hour window
        REQ_DELAY = 0.8           # ~0.8s between requests → 4500 req/hour safe margin

        if result_filename is None:
            result_filename = f"jobs_results_{self.model_name}.jsonl"

        jobs_results_file_path = os.path.join(self.config.out_folder, result_filename)
        jobs_awaiting_file_path = os.path.join(
            self.config.out_folder, f"jobs_awaiting_{self.model_name}.jsonl"
        )
        jobs_invalid_file_path = os.path.join(
            self.config.out_folder, f"jobs_invalid_{self.model_name}.jsonl"
        )
        
        jobs_success_file_path = os.path.join(
        self.config.out_folder, f"jobs_success_{self.model_name}.jsonl"
       )
        jobs_timing_file_path = os.path.join(
            self.config.out_folder, f"jobs_timing_{self.model_name}.jsonl"
        )

        result_mode = "a" if append_results else "w"
        result_file = open(jobs_results_file_path, result_mode)
        success_file = open(jobs_success_file_path, result_mode)
        timing_file = open(jobs_timing_file_path, result_mode)

        # Load job IDs
        if job_ids_file is not None:
            jobs_ids = read_jsonl(job_ids_file)
        elif jobs_ids is None:
            jobs_ids = self.jobs_ids

        jobs_ids_await = jobs_ids
        n_attempts = 0
        jobs_results = []
        jobs_ids_invalid = []
        workflow_enable_attempted = set()  # Track which repos we've tried to enable

        print(f"Starting evaluation: {len(jobs_ids_await)} jobs to check")

        while len(jobs_ids_await) > 0 and n_attempts < MAX_ATTEMPTS:
            n_attempts += 1
            print(f"\nCycle {n_attempts}: polling all {len(jobs_ids_await)} jobs")

            new_waiting = []
            start_time = time.time()

            # On the first few cycles, recover only the repository-level
            # Actions permission. Never enable individual workflows.
            if n_attempts <= 3:
                repos_to_enable = set()
                for job in jobs_ids_await:
                    repo_name = job.get("repo_name")
                    if repo_name and repo_name not in workflow_enable_attempted:
                        repos_to_enable.add(repo_name)

                if repos_to_enable:
                    from .benchmark_functions import ensure_all_workflows_enabled
                    print(
                        f"\n[AUTO-ENABLE] Checking Actions for "
                        f"{len(repos_to_enable)} repositories..."
                    )
                    for repo_name in repos_to_enable:
                        try:
                            repo_enabled = ensure_all_workflows_enabled(
                                repo_name, self.credentials, self.config
                            )
                            workflow_enable_attempted.add(repo_name)
                            if not repo_enabled:
                                print(
                                    f"  [WARN] Actions recovery was incomplete "
                                    f"for {repo_name}"
                                )
                        except Exception as e:
                            print(f"  [WARN] Could not recover Actions for {repo_name}: {e}")
                            workflow_enable_attempted.add(repo_name)
                    print()

            start_time = time.time()

            for job_id in jobs_ids_await:
                try:
                    job_url, conclusion, timing_metrics = get_results(
                        job_id, self.config, self.credentials
                    )
                except Exception as e:
                    print(f"Warning: API error for {job_id.get('repo_name')}: {e}")
                    new_waiting.append(job_id)
                    time.sleep(REQ_DELAY)
                    continue

                # Detect API rate limit response
                if isinstance(job_url, dict) and "API rate limit" in str(job_url):
                    print("Rate limit reached. Sleeping 15 minutes before retrying...")
                    time.sleep(900)
                    new_waiting.append(job_id)
                    continue

                # Categorize job state
                if conclusion == "waiting":
                    new_waiting.append(job_id)
                elif conclusion == "error":
                    jobs_ids_invalid.append(job_id)
                else:
                    job_id["url"] = job_url
                    job_id["conclusion"] = conclusion

                    # Save full timing details to separate file
                    if timing_metrics:
                        timing_record = {
                            "id": job_id.get("id"),
                            "repo_name": job_id.get("repo_name"),
                            "conclusion": conclusion,
                            "timing": timing_metrics,
                        }
                        json.dump(timing_record, timing_file)
                        timing_file.write("\n")
                        timing_file.flush()

                        # Keep only summary timing in results
                        job_id["timing"] = {
                            "execution_time_seconds": timing_metrics.get("execution_time_seconds"),
                            "queue_delay_seconds": timing_metrics.get("queue_delay_seconds"),
                            "num_jobs": timing_metrics.get("num_jobs"),
                        }

                    jobs_results.append(job_id)
                    json.dump(job_id, result_file)
                    result_file.write("\n")
                    if conclusion == "success":
                        json.dump(job_id, success_file)
                        success_file.write("\n")

                # Delay between requests to avoid hitting limit
                time.sleep(REQ_DELAY)

            jobs_ids_await = new_waiting

            # Save intermediate states
            save_jsonl(jobs_awaiting_file_path, jobs_ids_await)
            save_jsonl(jobs_invalid_file_path, jobs_ids_invalid)

            elapsed = (time.time() - start_time) / 60
            print(f"Cycle {n_attempts} done in {elapsed:.1f} minutes.")
            print(f"Results: {len(jobs_results)} success, "
                f"{len(jobs_ids_invalid)} invalid, {len(jobs_ids_await)} waiting.")

            # Wait before next cycle if needed
            if len(jobs_ids_await) > 0 and n_attempts < MAX_ATTEMPTS:
                print(f"Sleeping {WAIT_INTERVAL/60:.0f} minutes before next cycle...")
                time.sleep(WAIT_INTERVAL)

        result_file.close()
        success_file.close()
        timing_file.close()

        print("\nFinal summary:")
        print(f"Completed: {len(jobs_results)}")
        print(f"Invalid: {len(jobs_ids_invalid)}")
        print(f"Still waiting: {len(jobs_ids_await)} after {MAX_ATTEMPTS} attempts")

        self.jobs_results = jobs_results
        return jobs_results

    def get_results(self, job_ids_file=None, result_filename=None):
        out_dir = self.config.out_folder
        model = self.model_name

        jobs_ids_path = job_ids_file or os.path.join(out_dir, f"jobs_ids_{model}.jsonl")
        jobs_results_path = os.path.join(out_dir, f"jobs_results_{model}.jsonl")
        jobs_inv_path = os.path.join(out_dir, f"jobs_invalid_{model}.jsonl")

        # SOURCE OF TRUTH: all pushed jobs
        all_jobs = _read_jsonl(jobs_ids_path)

        # previously known completed jobs
        jobs_results = _read_jsonl(jobs_results_path)

        # previously known invalid/error jobs
        jobs_ids_invalid = _read_jsonl(jobs_inv_path)

        # derive "await" as: all_jobs - already_completed - already_invalid
        done_ids = {str(r.get("id")) for r in jobs_results}
        invalid_ids = {str(r.get("id")) for r in jobs_ids_invalid}
        jobs_ids_await = [j for j in all_jobs if str(j.get("id")) not in done_ids | invalid_ids]

        finalize_after_last_poll(
            self,
            jobs_results=jobs_results,
            jobs_ids_await=jobs_ids_await,
            jobs_ids_invalid=jobs_ids_invalid,
            stream_results_path=jobs_results_path,
            out_dir=out_dir,
            model_name=model,
            jobs_ids_path=jobs_ids_path,   # <-- add this param in fast_fail_detail
            dataset_path=getattr(self, "dataset_path", None)
        )

    def eval_dataset(
        self,
        fix_repo_function,
        dataset_info: Optional[str] = None,
        num_dp: Optional[int] = None,
        ids_list: Optional[List] = None,
        force_download: bool = False,
        result_filename: Optional[str] = None,
        resume: bool = False,
    ):
        """
        Evaluate the benchmark on either a local or online dataset.
        """
        print("---------------- Loading dataset -------------------")
        self.get_dataset(
            dataset_info=dataset_info,
            num_dp=num_dp,
            force_download=force_download,
        )
        
        self.dataset_path = dataset_info 

        if ids_list is not None:
            # self.dataset = self.dataset.filter(lambda example: filter_by_id(example, ids_list))
            self.dataset = [
                ex for ex in self.dataset
                if filter_by_id(ex, ids_list)
            ]

        print(f"Got {len(self.dataset)} datapoints to evaluate")
        print("---------------- Running datapoints -------------------")
        self.run_dataset(fix_repo_function, resume=resume)

        print("---------------- Getting results -------------------")
        self.eval_jobs(result_filename=result_filename, append_results=resume)

    def run_datapoint(self, datapoint, fix_repo_function):
        # This method is for debugging reasons
        jobs_ids_file_path = os.path.join(
            self.config.out_folder, f"jobs_ids_{self.model_name}.jsonl"
        )
        with open(jobs_ids_file_path, "w") as writer:
            job_identificator = process_datapoint(
                datapoint, fix_repo_function, self.config, self.credentials,
                skip_upstream_sync=self.skip_upstream_sync
            )
            json.dump(job_identificator, writer)
            writer.write("\n")
            
        return job_identificator

    def eval_datapoint(self, job_identificator):
        # This method is for debugging reasons
        pass

    def run_multilevel_evaluation(
        self,
        dataset_path: Optional[str] = None,
        results_file: Optional[str] = None,
        output_file: Optional[str] = None
    ):
        """
        Run multi-level evaluation on completed benchmark results.

        This performs three-level analysis:
        - Level 1: Targeted Fix (specific failure step from logs)
        - Level 2: Extended Fix (additional failures beyond first)
        - Level 3: Complete Fix (entire pipeline passes)

        Args:
            dataset_path: Path to dataset file (default: from config)
            results_file: Path to results JSONL (default: jobs_results_{model}.jsonl)
            output_file: Path to save detailed evaluation (default: multilevel_evaluation_{model}.jsonl)

        Returns:
            Summary statistics dictionary
        """
        from multilevel_evaluator import MultiLevelEvaluator

        # Initialize evaluator
        evaluator = MultiLevelEvaluator(self.config, self.credentials)

        # Set paths
        if dataset_path is None:
            dataset_path = getattr(self, "dataset_path", None)
            if dataset_path is None:
                dataset_path = os.path.join(self.config.base_dir, "dataset", "lca_dataset.parquet")

        if results_file is None:
            results_file = os.path.join(self.config.out_folder, f"jobs_results_{self.model_name}.jsonl")

        if output_file is None:
            output_file = os.path.join(self.config.out_folder, f"multilevel_evaluation_{self.model_name}.jsonl")

        print("\n" + "="*80)
        print("RUNNING MULTI-LEVEL EVALUATION")
        print("="*80)
        print(f"Dataset: {dataset_path}")
        print(f"Results: {results_file}")
        print(f"Output:  {output_file}")
        print("="*80 + "\n")

        # Run evaluation
        summary = evaluator.evaluate_all_repairs(dataset_path, results_file, output_file)

        # Print summary
        evaluator.print_summary(summary)

        # Save summary to JSON
        summary_file = output_file.replace(".jsonl", "_summary.json")
        with open(summary_file, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\n Detailed evaluation saved to: {output_file}")
        print(f" Summary saved to: {summary_file}\n")

        return summary
