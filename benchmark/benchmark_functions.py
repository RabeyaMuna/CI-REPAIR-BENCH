import os
import io
import re
import json
import mmap
import git
import requests
import subprocess
from git import GitCommandError
from ruamel.yaml import YAML

def format_workflows_with_prettier(repo_path):
    """
    Format all workflow files in .github/workflows using prettier to ensure consistent formatting.
    This prevents indentation and formatting issues before pushing.
    """
    workflow_dir = os.path.join(repo_path, ".github", "workflows")

    if not os.path.exists(workflow_dir):
        return

    # Find all YAML workflow files
    workflow_files = [
        os.path.join(workflow_dir, f)
        for f in os.listdir(workflow_dir)
        if f.endswith(('.yml', '.yaml'))
    ]

    if not workflow_files:
        return

    try:
        # Run prettier on all workflow files
        cmd = ["prettier", "--write", "--parser", "yaml"] + workflow_files
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30
        )

        if result.returncode == 0:
            print(f"[INFO] Formatted {len(workflow_files)} workflow file(s) with prettier")
        else:
            print(f"[WARN] Prettier formatting had issues: {result.stderr}")
    except FileNotFoundError:
        print("[WARN] prettier not found - skipping workflow formatting")
    except subprocess.TimeoutExpired:
        print("[WARN] prettier timed out - skipping workflow formatting")
    except Exception as e:
        print(f"[WARN] Could not format workflows with prettier: {e}")

def edit_workflow_push(workflow_file):
    """
    editing workflow.yaml so, that it would be run on push
    """

    yaml = YAML() 
    with open(workflow_file, "r") as file:
        yaml_data = yaml.load(file)
        
    yaml_data["on"] = "push"
    
    with open(workflow_file, "w") as file:
        yaml.dump(yaml_data, file)

def extract_referenced_workflows(workflow_file):
    """Find reusable workflow references to preserve them."""
    yaml = YAML()
    with open(workflow_file, "r") as file:
        yaml_data = yaml.load(file)
    referenced = set()

    def _scan(value):
        if isinstance(value, str):
            matches = re.findall(r"\.github/workflows/([\w\-.\/]+(?:\.yml|\.yaml))", value)
            for m in matches:
                referenced.add(os.path.basename(m))
        elif isinstance(value, list):
            for item in value:
                _scan(item)
        elif isinstance(value, dict):
            for _, v in value.items():
                _scan(v)

    _scan(yaml_data)
    return referenced

def delete_unreferenced_workflows(workflow_dir, referenced_files):
    """Delete only workflows not referenced anywhere."""
    existing_files = [
        f for f in os.listdir(workflow_dir)
        if os.path.isfile(os.path.join(workflow_dir, f)) and f.endswith((".yml", ".yaml"))
    ]
    for filename in existing_files:
        if filename not in referenced_files:
            try:
                os.remove(os.path.join(workflow_dir, filename))
            except Exception as e:
                print(f"[WARN] Could not delete {filename}: {e}")

def copy_and_edit_workflow_file(datapoint, repo):
    """
    Copies and minimally edits a workflow file:
      - Adds 'push' trigger if missing.
      - Normalizes deprecated runners only if found.
      - Keeps formatting, comments, and structure identical.
    """

    workflow_dir = os.path.join(repo.working_dir, ".github", "workflows")
    os.makedirs(workflow_dir, exist_ok=True)

    workflow_path = datapoint.get("workflow_path")
    workflow_content = datapoint.get("workflow")

    if not workflow_path or not os.path.isfile(os.path.join(repo.working_dir, workflow_path)):
        print(f"[WARN] Workflow path invalid or missing for {datapoint['id']}: {workflow_path}")
        return

    target_file = os.path.join(workflow_dir, os.path.basename(workflow_path))

    # --- Load workflow YAML ---
    if workflow_content:
        yaml = YAML()
        yaml.preserve_quotes = True
        yaml_data = yaml.load(io.StringIO(workflow_content))
        
        with open(target_file, "w", encoding="utf-8") as f:
          yaml.dump(yaml_data, f)
    
    edit_workflow_push(target_file)
    
    reference_files = extract_referenced_workflows(target_file)

    reference_files.add(os.path.basename(target_file))

    delete_unreferenced_workflows(workflow_dir, reference_files)

    # Remove actions.lock if it exists - we're modifying workflows so lockfile will be invalid
    lockfile_path = os.path.join(workflow_dir, "actions.lock")
    if os.path.exists(lockfile_path):
        try:
            os.remove(lockfile_path)
            print(f"[INFO] Removed actions.lock (prevents lockfile validation errors)")
        except Exception as e:
            print(f"[WARN] Could not remove actions.lock: {e}")

    print(f"[INFO] Workflow updated: {target_file}")


def rename_precommit_files(repo_path):
    """
    rename pre-commit.yaml, so it will be run on push
    """
    workflow_dir = os.path.join(repo_path, ".github/workflows")
    
    for filename in os.listdir(workflow_dir):
        file_path = os.path.join(workflow_dir, filename)
        if os.path.isfile(file_path):
            if "pre-commit" in filename.lower():
                os.rename(
                    file_path, file_path.lower().replace("pre-commit", "precommit")
                )


def push_repo(repo, credentials, benchmark_owner, user_branch_name):
    """
    Pushes the corrected repo, return commit sha to use it for getting results
    """

    # Format workflow files with prettier before committing to avoid formatting issues
    format_workflows_with_prettier(repo.working_dir)

    # TODO think about adding only changed files
    repo.git.add(".")
    repo.git.add(update=True)

    # Check if there are any changes to commit
    if repo.is_dirty() or repo.untracked_files:
        repo.index.commit(user_branch_name)
    else:
        # No changes - create empty commit to trigger workflow anyway
        print("[INFO] No changes to commit - creating empty commit to trigger workflow")
        repo.git.commit("--allow-empty", "-m", user_branch_name)

    username = credentials["username"]
    token = credentials["token"]
    try:
        repo.delete_remote("origin")
    except:
        pass
    origin_url = (
        f"https://{username}:{token}@github.com/{benchmark_owner}/{repo.name}.git"
    )
    try:
        origin = repo.remote("origin")
        origin.set_url(origin_url)
    except Exception:
        origin = repo.create_remote("origin", origin_url)

    # Push with force to reset the branch if it exists, or create if not
    try:
        repo.git.push("--force", "--set-upstream", origin, repo.head.ref)
    except git.exc.GitCommandError as e:
        # Check if error is due to large files
        error_msg = str(e.stderr) if e.stderr else str(e)
        if 'Large files detected' in error_msg or 'file size limit' in error_msg or 'GH001' in error_msg:
            print(f"[SKIP] Push failed: Large files exceed GitHub limit")
            # Return special marker to indicate large file error
            return "LARGE_FILE_ERROR"
        else:
            # Re-raise other git errors
            raise

    # Get commit hash directly from git to ensure we get the latest commit
    # (repo.head.commit.hexsha may be stale after repo.git.commit())
    commit_hash = repo.git.rev_parse("HEAD")

    # A successful `git push` is sufficient here. The polling phase will query
    # GitHub for the workflow run by this commit, so an immediate remote lookup
    # only adds latency for every datapoint.
    print(f"[OK] Pushed commit {commit_hash[:8]}; workflow will be discovered by polling")

    return commit_hash


def get_repo(datapoint, repos_folder, test_username, benchmark_owner, credentials, skip_upstream_sync=False):
    """
    clones repo and switches it to the required commit
    creates branch with username

    Args:
        skip_upstream_sync: If True, skip upstream syncing for forks (assumes repos are pre-synced)
    """
    repos_folder = os.path.abspath(repos_folder)
    id = datapoint["id"]
    username = credentials["username"]
    token = credentials["token"]
    model_name = credentials["model"]
    repo_name, repo_owner = datapoint["repo_name"], datapoint["repo_owner"]
    # TODO add original branch name to new_branch_name?
    new_branch_name = f"{test_username}__{model_name}__id_{id}"
    commit_hash = datapoint["sha_fail"]
    repo_path = os.path.join(repos_folder, f"{repo_owner}__{repo_name}")
    repo_url = f"https://github.com/{benchmark_owner}/{repo_name}.git"
    origin_url = (
        f"https://{username}:{token}@github.com/{benchmark_owner}/{repo_name}.git"
    )
    # Check if this is a fork and get upstream info FIRST (unless skipping)
    upstream_url = None
    is_fork = False
    if not skip_upstream_sync:
        try:
            api_url = f"https://api.github.com/repos/{benchmark_owner}/{repo_name}"
            headers = {"Authorization": f"token {token}"}
            response = requests.get(api_url, headers=headers, timeout=10)

            if response.status_code == 200:
                repo_info = response.json()
                is_fork = repo_info.get("fork", False)
                if is_fork and "parent" in repo_info:
                    parent_full_name = repo_info["parent"]["full_name"]
                    parent_owner, parent_name = parent_full_name.split("/", 1)
                    upstream_url = f"https://github.com/{parent_owner}/{parent_name}.git"
                    print(f"[INFO] Detected fork of {parent_full_name}")
        except Exception as e:
            print(f"[WARN] Could not check fork status: {e}")
    else:
        print(f"[INFO] Skipping upstream sync (using pre-synced repos)")

    # Clone repo (without depth limit if it's a fork, to allow proper upstream sync)
    if (not os.path.exists(repo_path)) or (not os.listdir(repo_path)):
        if is_fork and upstream_url:
            # For forks, clone without depth limit to allow upstream sync
            print(f"[INFO] Cloning fork (full clone to enable upstream sync)...")
            repo = git.Repo.clone_from(repo_url, repo_path)
        else:
            repo = git.Repo.clone_from(repo_url, repo_path, depth=1)
    else:
        repo = git.Repo(repo_path)

    try:
        origin = repo.remote("origin")
    except:
        origin = repo.create_remote("origin", url=origin_url)

    # For forks: sync with upstream FIRST before fetching the specific commit (unless skipping)
    commit_fetched_from_upstream = False
    if is_fork and upstream_url and not skip_upstream_sync:
        print(f"[INFO] Syncing with upstream...")
        try:
            # Add or update upstream remote
            try:
                upstream = repo.remote("upstream")
                upstream.set_url(upstream_url)
            except:
                upstream = repo.create_remote("upstream", url=upstream_url)

            # Unshallow if needed
            try:
                repo.git.fetch("--unshallow")
            except:
                pass  # Already full clone

            # Fetch everything from upstream to get all workflows and files
            print(f"[INFO] Fetching all refs from upstream...")
            repo.git.fetch("upstream", "--tags", "--force", "--prune")

            # CRITICAL FIX: Merge upstream's .github/workflows to get latest actions.lock
            try:
                print(f"[INFO] Merging upstream workflow files (fixes actions-lock errors)...")
                # Checkout to workflows from upstream to get latest actions.lock
                try:
                    repo.git.checkout("upstream/main", "--", ".github/workflows/")
                    print(f"[OK] Updated .github/workflows/ from upstream (includes actions.lock)")
                except:
                    try:
                        repo.git.checkout("upstream/master", "--", ".github/workflows/")
                        print(f"[OK] Updated .github/workflows/ from upstream (includes actions.lock)")
                    except:
                        print(f"[INFO] Could not checkout workflows from upstream")
            except Exception as e:
                print(f"[WARN] Could not merge upstream workflows: {e}")

            # Try to fetch the specific commit from upstream FIRST
            try:
                print(f"[INFO] Fetching commit {commit_hash[:8]} from upstream...")
                repo.git.fetch("upstream", commit_hash)
                # Verify the commit exists
                repo.git.execute(["git", "cat-file", "-e", commit_hash])
                commit_fetched_from_upstream = True
                print(f"[OK] Commit found in upstream")
            except:
                print(f"[INFO] Commit not in upstream, will fetch from fork")

        except Exception as e:
            print(f"[WARN] Could not sync with upstream: {e}")
            print(f"[INFO] Continuing with fork only...")

    # Fetch from origin if we didn't get it from upstream
    if not commit_fetched_from_upstream:
        print(f"[INFO] Fetching commit {commit_hash[:8]} from fork...")
        repo.git.fetch("origin", commit_hash)

    # Reset to the commit
    try:
        repo.git.reset("--hard", commit_hash)
    except Exception as e:
        print(e)
        repo.git.checkout(commit_hash)
    # remove excessive files
    repo.git.clean("-fdx")

    # Force delete the branch if it exists to ensure clean state
    # This prevents large files from previous runs from persisting
    try:
        repo.delete_head(new_branch_name, force=True)
    except:
        pass  # Branch doesn't exist, which is fine

    # Create fresh branch from current (clean) state
    repo.create_head(new_branch_name, force=True)
    # TODO note that you should ban usage of the .git folder.
    # You need flag "-B" to checkout to the current state. Otherwise, the old brach state would be used
    repo.git.checkout(new_branch_name)  # Use regular checkout since branch is fresh

    # For forks: bring in .github/workflows from upstream's default branch (unless skipping)
    # This ensures we have the latest workflow definitions even if they weren't in sha_fail
    if is_fork and upstream_url and not skip_upstream_sync:
        try:
            print(f"[INFO] Merging .github/workflows from upstream default branch...")
            # Get upstream's default branch name
            default_branch = "main"  # fallback
            try:
                # Try to detect the actual default branch
                branches = repo.git.execute(["git", "branch", "-r", "--list", "upstream/*"]).split("\n")
                for b in branches:
                    b = b.strip()
                    if "upstream/main" in b:
                        default_branch = "main"
                        break
                    elif "upstream/master" in b:
                        default_branch = "master"
                        break
            except:
                pass

            # Checkout .github/workflows from upstream default branch
            # This brings in the latest workflows while keeping the rest at sha_fail
            try:
                repo.git.checkout(f"upstream/{default_branch}", "--", ".github/workflows")
                # Check if anything was actually checked out
                status = repo.git.status("--short")
                if status:
                    print(f"[OK] Updated workflows from upstream/{default_branch}")
                    # Commit the workflow updates
                    repo.git.add(".github/workflows")
                    try:
                        repo.git.commit("-m", f"Merge workflows from upstream/{default_branch} for testing")
                        print(f"[OK] Committed workflow updates")
                    except:
                        print(f"[INFO] No workflow changes to commit")
                else:
                    print(f"[INFO] Workflows already up to date")
            except Exception as e:
                print(f"[INFO] Could not merge workflows from upstream (may not exist): {e}")
        except Exception as e:
            print(f"[WARN] Could not merge workflows from upstream: {e}")

    repo.name, repo.owner = repo_name, repo_owner

    return repo, new_branch_name


def ensure_all_workflows_enabled(repo_name, credentials, config):
    """
    Enable ALL workflows in a repository that are disabled due to inactivity.

    GitHub auto-disables all workflows on inactive forks. This function:
    1. Lists all workflows in the repository
    2. Checks each workflow's state (active/disabled/inactive)
    3. Enables any disabled workflows
    4. Verifies workflows are enabled after the operation

    Returns:
        tuple: (success: bool, enabled_count: int)
               success=True if all workflows are active, False otherwise
    """
    token = credentials["token"]
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json"
    }

    # List all workflows in the repository
    list_url = f"https://api.github.com/repos/{config.benchmark_owner}/{repo_name}/actions/workflows"

    try:
        # Step 1: Get all workflows
        response = requests.get(list_url, headers=headers, timeout=20)
        if not response.ok:
            print(f"[WARN] Could not list workflows: HTTP {response.status_code}")
            return False, 0

        data = response.json()
        workflows = data.get("workflows", [])

        if not workflows:
            print(f"[INFO] No workflows found in {repo_name}")
            return True, 0  # No workflows to enable, so success

        # Step 2: Check state and enable disabled workflows
        print(f"[INFO] Found {len(workflows)} workflow(s) in {repo_name}")
        enabled_count = 0
        disabled_workflows = []

        for workflow in workflows:
            workflow_id = workflow.get("id")
            workflow_name = workflow.get("name", workflow.get("path", "unknown"))
            state = workflow.get("state")

            if state == "disabled_inactivity":
                disabled_workflows.append((workflow_id, workflow_name))
                print(f"[INFO] Workflow '{workflow_name}' is disabled_inactivity - enabling...")

                # Enable the workflow
                enable_url = f"https://api.github.com/repos/{config.benchmark_owner}/{repo_name}/actions/workflows/{workflow_id}/enable"
                enable_response = requests.put(enable_url, headers=headers, timeout=20)

                if enable_response.status_code == 204:
                    print(f"[OK] Workflow '{workflow_name}' enabled successfully")
                    enabled_count += 1
                else:
                    print(f"[ERROR] Failed to enable workflow '{workflow_name}': HTTP {enable_response.status_code}")
                    return False, enabled_count
            elif state == "active":
                print(f"[OK] Workflow '{workflow_name}' is already active")
            elif state in ("disabled_manually", "disabled_fork"):
                print(f"[WARN] Workflow '{workflow_name}' is {state} - cannot auto-enable")
            else:
                print(f"[INFO] Workflow '{workflow_name}' state: {state}")

        # Step 3: Verify all workflows are now active (if we enabled any)
        if enabled_count > 0:
            print(f"[INFO] Verifying {enabled_count} workflow(s) were enabled...")
            import time
            time.sleep(2)  # Brief delay to allow GitHub API to update

            # Re-fetch workflows to verify
            verify_response = requests.get(list_url, headers=headers, timeout=20)
            if verify_response.ok:
                verify_data = verify_response.json()
                verify_workflows = verify_data.get("workflows", [])

                still_disabled = []
                for workflow in verify_workflows:
                    if workflow.get("state") == "disabled_inactivity":
                        still_disabled.append(workflow.get("name", workflow.get("path", "unknown")))

                if still_disabled:
                    print(f"[ERROR] {len(still_disabled)} workflow(s) still disabled: {', '.join(still_disabled)}")
                    return False, enabled_count
                else:
                    print(f"[OK] All workflows verified as active in {repo_name}")
                    return True, enabled_count
            else:
                print(f"[WARN] Could not verify workflow states: HTTP {verify_response.status_code}")
                # Continue anyway - we'll find out when the push happens
                return True, enabled_count
        else:
            print(f"[OK] All {len(workflows)} workflow(s) in {repo_name} are already enabled")
            return True, 0

    except Exception as e:
        print(f"[ERROR] Error checking/enabling workflows: {e}")
        import traceback
        traceback.print_exc()
        return False, 0


def ensure_workflow_enabled(repo_name, workflow_path, credentials, config):
    """
    Check if a workflow is disabled and enable it if needed.

    GitHub auto-disables workflows on inactive forks. This ensures
    the workflow is active before pushing.
    """
    import os

    workflow_file = os.path.basename(workflow_path)
    token = credentials["token"]
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json"
    }

    # Get workflow state
    url = f"https://api.github.com/repos/{config.benchmark_owner}/{repo_name}/actions/workflows/{workflow_file}"

    try:
        response = requests.get(url, headers=headers, timeout=20)
        if not response.ok:
            print(f"[WARN] Could not check workflow state: HTTP {response.status_code}")
            return False

        data = response.json()
        state = data.get("state")
        workflow_id = data.get("id")

        if state == "disabled_inactivity":
            print(f"[INFO] Workflow {workflow_file} is disabled, enabling...")

            # Enable the workflow
            enable_url = f"https://api.github.com/repos/{config.benchmark_owner}/{repo_name}/actions/workflows/{workflow_id}/enable"
            enable_response = requests.put(enable_url, headers=headers, timeout=20)

            if enable_response.status_code == 204:
                print(f"[OK] Workflow {workflow_file} enabled successfully")
                return True
            else:
                print(f"[WARN] Failed to enable workflow: HTTP {enable_response.status_code}")
                return False
        elif state == "active":
            print(f"[OK] Workflow {workflow_file} is already active")
            return True
        else:
            print(f"[INFO] Workflow state: {state}")
            return True

    except Exception as e:
        print(f"[WARN] Error checking/enabling workflow: {e}")
        return False


def get_run_data(
    repo_name,
    commit_sha,
    credentials,
    config,
    max_retries=3,
    wait_time=5,
    workflow_path=None,
):
    """
    Fetch workflow run data for a commit with retry logic.

    Args:
        repo_name: Repository name
        commit_sha: Commit SHA to check
        credentials: GitHub credentials dict with 'token'
        config: Config object with benchmark_owner
        max_retries: Number of retries if workflow not found (default: 3)
        wait_time: Seconds to wait between retries (default: 5)

    Returns:
        (job_url, conclusion) tuple
    """
    import time

    token = credentials["token"]
    headers = {"Authorization": f"token {token}"}
    runs_url = f"https://api.github.com/repos/{config.benchmark_owner}/{repo_name}/actions/runs"

    for attempt in range(max_retries):
        try:
            response = requests.get(
                runs_url,
                headers=headers,
                params={"head_sha": commit_sha, "per_page": 100},
                timeout=30,
            )

            # Check for API errors
            if not response.ok:
                print(f"[API Error {response.status_code}] {runs_url}")
                if attempt < max_retries - 1:
                    print(f"  Retrying in {wait_time}s... ({attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                    continue
                else:
                    return "", "waiting", {}

            data = response.json()
            workflow_runs = data.get("workflow_runs", [])

            # A commit can have several workflow runs, including an automatically
            # cancelled run followed by a successful replacement. Restrict the
            # candidates to the requested workflow and use the newest run only.
            if workflow_path:
                # Normalize workflow path: ensure it starts with .github/workflows/
                requested_path = workflow_path.lstrip("/").split("@", 1)[0]
                # If path doesn't start with '.github', add the dot
                if requested_path.startswith("github/workflows/"):
                    requested_path = "." + requested_path

                matching_runs = [
                    run
                    for run in workflow_runs
                    if str(run.get("path") or "").lstrip("/").split("@", 1)[0]
                    == requested_path
                ]
                workflow_runs = matching_runs

            # No workflow runs found yet - workflow may not have started
            if not workflow_runs:
                if attempt < max_retries - 1:
                    print(f"  No workflow runs found yet, retrying in {wait_time}s... ({attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"  No workflow runs after {max_retries} attempts - workflow may not have triggered")
                    return "", "waiting", {}

            latest_run = max(
                workflow_runs,
                key=lambda run: (str(run.get("created_at") or ""), int(run.get("id") or 0)),
            )
            job_url = latest_run.get("html_url", "")
            status = str(latest_run.get("status") or "").lower()
            run_conclusion = str(latest_run.get("conclusion") or "").lower()

            # Extract timing metrics from the API response
            timing_metrics = {
                "created_at": latest_run.get("created_at"),
                "run_started_at": latest_run.get("run_started_at"),
                "updated_at": latest_run.get("updated_at"),
                "run_attempt": latest_run.get("run_attempt", 1),
                "run_number": latest_run.get("run_number"),
            }

            # Calculate workflow-level timing (now deprecated, use job-level instead)
            if latest_run.get("run_started_at") and latest_run.get("created_at"):
                from datetime import datetime
                try:
                    created = datetime.fromisoformat(latest_run["created_at"].replace("Z", "+00:00"))
                    started = datetime.fromisoformat(latest_run["run_started_at"].replace("Z", "+00:00"))
                    workflow_queue_delay = (started - created).total_seconds()
                    timing_metrics["workflow_queue_delay_seconds"] = workflow_queue_delay
                except:
                    pass

            if status == "completed" and latest_run.get("run_started_at") and latest_run.get("updated_at"):
                from datetime import datetime
                try:
                    started = datetime.fromisoformat(latest_run["run_started_at"].replace("Z", "+00:00"))
                    completed = datetime.fromisoformat(latest_run["updated_at"].replace("Z", "+00:00"))
                    execution_time_seconds = (completed - started).total_seconds()
                    timing_metrics["execution_time_seconds"] = execution_time_seconds
                except:
                    pass

            # Fetch job-level timing data (THIS IS THE REAL QUEUE DELAY)
            run_id = latest_run.get("id")
            if run_id:
                try:
                    jobs_url = f"https://api.github.com/repos/{config.benchmark_owner}/{repo_name}/actions/runs/{run_id}/jobs"
                    jobs_response = requests.get(jobs_url, headers=headers, params={"per_page": 100}, timeout=30)

                    if jobs_response.ok:
                        jobs_data = jobs_response.json()
                        jobs = jobs_data.get("jobs", [])

                        job_queue_delays = []
                        job_execution_times = []
                        job_details = []

                        from datetime import datetime
                        for job in jobs:
                            job_timing = {
                                "name": job.get("name"),
                                "status": job.get("status"),
                                "conclusion": job.get("conclusion"),
                                "created_at": job.get("created_at"),
                                "started_at": job.get("started_at"),
                                "completed_at": job.get("completed_at"),
                            }

                            # Calculate job queue delay (time waiting for runner)
                            if job.get("started_at") and job.get("created_at"):
                                try:
                                    job_created = datetime.fromisoformat(job["created_at"].replace("Z", "+00:00"))
                                    job_started = datetime.fromisoformat(job["started_at"].replace("Z", "+00:00"))
                                    job_queue_delay = (job_started - job_created).total_seconds()
                                    job_timing["queue_delay_seconds"] = job_queue_delay
                                    job_queue_delays.append(job_queue_delay)
                                except:
                                    pass

                            # Calculate job execution time
                            if job.get("completed_at") and job.get("started_at"):
                                try:
                                    job_started = datetime.fromisoformat(job["started_at"].replace("Z", "+00:00"))
                                    job_completed = datetime.fromisoformat(job["completed_at"].replace("Z", "+00:00"))
                                    job_exec_time = (job_completed - job_started).total_seconds()
                                    job_timing["execution_seconds"] = job_exec_time
                                    job_execution_times.append(job_exec_time)
                                except:
                                    pass

                            job_details.append(job_timing)

                        # Add job-level aggregated metrics
                        if job_queue_delays:
                            import statistics
                            timing_metrics["job_queue_delay_mean"] = statistics.mean(job_queue_delays)
                            timing_metrics["job_queue_delay_max"] = max(job_queue_delays)
                            timing_metrics["job_queue_delay_total"] = sum(job_queue_delays)

                        if job_execution_times:
                            timing_metrics["job_execution_time_total"] = sum(job_execution_times)

                        timing_metrics["jobs"] = job_details
                        timing_metrics["num_jobs"] = len(jobs)

                        # Set the REAL queue_delay_seconds to job-level mean
                        if job_queue_delays:
                            timing_metrics["queue_delay_seconds"] = statistics.mean(job_queue_delays)
                        else:
                            timing_metrics["queue_delay_seconds"] = timing_metrics.get("workflow_queue_delay_seconds", 0)

                except Exception as e:
                    print(f"[WARN] Could not fetch job-level timing: {e}")
                    # Fallback to workflow-level timing
                    timing_metrics["queue_delay_seconds"] = timing_metrics.get("workflow_queue_delay_seconds", 0)

            # The workflow-run conclusion is authoritative for this run. Do not
            # mix it with checks belonging to older runs of the same commit.
            if status != "completed":
                conclusion = "waiting"
            elif run_conclusion == "timed_out":
                conclusion = "timeout"
            elif run_conclusion in ("success", "failure", "cancelled"):
                conclusion = run_conclusion
            else:
                # Unexpected state - log for debugging
                log_file_path = os.path.join(config.out_folder, "out_logs.txt")
                os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
                with open(log_file_path, "a") as f:
                    f.write("--------------------DP BEGIN----------------------- \n")
                    f.write(f"Repo: {repo_name}, Commit: {commit_sha}\n")
                    f.write(f"Workflow path: {workflow_path}\n")
                    f.write(f"Run status: {status}\n")
                    f.write(f"Run conclusion: {run_conclusion}\n")
                    f.write(f"Run: {latest_run}\n")
                    f.write("---------------------DP END------------------------- \n")
                conclusion = "waiting"

            return job_url, conclusion, timing_metrics

        except requests.exceptions.RequestException as e:
            print(f"[Network Error] {e}")
            if attempt < max_retries - 1:
                print(f"  Retrying in {wait_time}s... ({attempt + 1}/{max_retries})")
                time.sleep(wait_time)
                continue
            else:
                return "", "waiting", {}

        except Exception as e:
            print(f"[Unexpected Error] {e}")
            if attempt < max_retries - 1:
                time.sleep(wait_time)
                continue
            else:
                return "", "waiting", {}

    # Should never reach here, but just in case
    return "", "waiting", {}


def fix_none(datapoint, repo_path, repo=None, out_folder=None):
    return None


def fix_apply_diff(datapoint, repo_path, repo, out_folder):
    commit_sha = datapoint["sha_fail"][:7]
    # Absolute path so repo.git.apply (cwd=repo dir) can find the file.
    diff_path = os.path.abspath(os.path.join(out_folder, f"{commit_sha}.diff"))
    with open(diff_path, "w") as f:
        f.write(datapoint["diff"])

    try:
        repo.git.apply(diff_path)
    except GitCommandError as err:
        print(f"Sha = {datapoint['sha_fail']}")
        print(f"An error occurred while running the git command: {err}")
    os.remove(diff_path)
    return None


def process_datapoint(datapoint, fix_repo_function, config, credentials, skip_upstream_sync=False):
    """
    fix_repo_function - function that takes repo path and datapoint, repo object and out_folder.
    it should edit the repo in the folder, nothing to return
    skip_upstream_sync - if True, skip upstream syncing for forks (assumes repos are pre-synced)
    credentials are passed in the following format:
    {'token': token, 'username': username}
    """

    # Avoid loading exceptionally large generated patches; still trigger CI.
    skip_patch = False
    if fix_repo_function is fix_apply_generated_patch:
        prediction_file = os.path.join(config.out_folder, "preds.json")
        if os.path.isfile(prediction_file):
            offsets = _prediction_offsets(prediction_file)
            key = next((key for key in (str(datapoint["id"]), str(datapoint.get("sha_fail", "")))
                        if key in offsets), None)
            if key is not None:
                start, end = offsets[key]
                patch_bytes = end - start
                if patch_bytes > 100_000_000:
                    from datetime import datetime, timezone
                    fallback_file = os.path.join(config.out_folder, "large_patch_fallbacks.jsonl")
                    with open(fallback_file, "a") as output:
                        output.write(json.dumps({
                            "id": datapoint["id"],
                            "repo_name": datapoint["repo_name"],
                            "reason": "large_prediction",
                            "action": "push_without_patch",
                            "patch_bytes": patch_bytes,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }) + "\n")
                    print(f"[FALLBACK] ID {datapoint['id']}: patch is {patch_bytes / 1_000_000:.1f} MB; pushing without patch")
                    skip_patch = True

    # TODO think, what to do if test_username (which converts to a branch) is already present
    repo, user_branch_name = get_repo(
        datapoint,
        config.repos_folder,
        config.test_username,
        config.benchmark_owner,
        credentials,
        skip_upstream_sync=skip_upstream_sync,
    )

    # IMPORTANT: Apply patch BEFORE modifying workflow
    # This ensures the patch applies to the original file state (sha_fail)
    # and avoids "corrupt patch" errors when patch also modifies the workflow
    #
    # The fix_repo_function will:
    # 1. Validate workflow changes (if any)
    # 2. Filter out invalid workflow changes
    # 3. Apply the remaining patch
    fix_result = None if skip_patch else fix_repo_function(
        datapoint, repo.working_dir, repo, config.out_folder
    )

    # Prepares workflow file: Moves target workflow file to .github/workflows
    # and adds 'push' trigger so the workflow runs on our test push
    # NOTE: This happens AFTER applying the patch to avoid conflicts
    copy_and_edit_workflow_file(datapoint, repo)

    # IMPORTANT: Enable GitHub Actions at repository level FIRST
    # GitHub disables Actions on inactive forks - must enable at repo level before workflows
    print(f"[INFO] Enabling GitHub Actions for {repo.name}...")
    actions_enabled = False
    actions_error = None
    try:
        actions_url = f"https://api.github.com/repos/{config.benchmark_owner}/{repo.name}/actions/permissions"
        actions_headers = {
            "Authorization": f"token {credentials['token']}",
            "Accept": "application/vnd.github+json"
        }
        # 1) Check the current state. A 403 here means the token can push but is
        # not an admin of this repo, so it can never turn Actions on.
        state_response = requests.get(actions_url, headers=actions_headers, timeout=20)
        if not state_response.ok:
            actions_error = f"cannot read Actions settings: HTTP {state_response.status_code}"
        elif state_response.json().get("enabled") is True:
            actions_enabled = True
            print(f"[OK] Actions already enabled for {repo.name}")
        else:
            # 2) Disabled -> enable it.
            print(f"[INFO] Actions disabled for {repo.name} - enabling...")
            actions_response = requests.put(
                actions_url,
                headers=actions_headers,
                json={"enabled": True, "allowed_actions": "all"},
                timeout=20
            )
            if actions_response.status_code not in [200, 204]:
                actions_error = f"enable failed: HTTP {actions_response.status_code}"
            else:
                # 3) A successful PUT is not proof: re-read the live state.
                verify_response = requests.get(actions_url, headers=actions_headers, timeout=20)
                if not verify_response.ok:
                    actions_error = f"verify failed: HTTP {verify_response.status_code}"
                elif verify_response.json().get("enabled") is not True:
                    actions_error = "Actions still disabled after enable"
                else:
                    actions_enabled = True
                    print(f"[OK] Actions enabled for {repo.name}")

        if actions_enabled:
            # Set workflow permissions to read/write (required for some workflows)
            workflow_perm_url = f"https://api.github.com/repos/{config.benchmark_owner}/{repo.name}/actions/permissions/workflow"
            try:
                requests.put(
                    workflow_perm_url,
                    headers=actions_headers,
                    json={"default_workflow_permissions": "write", "can_approve_pull_request_reviews": False},
                    timeout=20,
                )
            except Exception:
                pass

            # Allow all third-party actions (some workflows use them)
            selected_actions_url = f"https://api.github.com/repos/{config.benchmark_owner}/{repo.name}/actions/permissions/selected-actions"
            try:
                requests.put(
                    selected_actions_url,
                    headers=actions_headers,
                    json={"github_owned_allowed": True, "verified_allowed": True, "patterns_allowed": ["*"]},
                    timeout=20,
                )
            except Exception:
                pass

    except Exception as e:
        actions_error = f"error enabling Actions: {e}"

    if not actions_enabled:
        print(f"[ERROR] Could not enable Actions for {repo.name} ({actions_error}) - skipping push")
        from datetime import datetime, timezone
        error_file = os.path.join(config.out_folder, "workflow_enable_failures.jsonl")
        with open(error_file, "a") as f:
            f.write(json.dumps({
                "id": datapoint["id"],
                "repo_name": repo.name,
                "reason": "failed_to_enable_repository_actions",
                "detail": actions_error,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }) + "\n")
        return None

    # IMPORTANT: Enable ALL workflows before pushing, not just the target workflow.
    # GitHub disables ALL workflows on inactive forks, so we need to enable them all
    # to ensure the test runs properly.
    print(f"[INFO] Checking and enabling all workflows in {repo.name}...")
    success, enabled_count = ensure_all_workflows_enabled(repo.name, credentials, config)

    if not success:
        print(f"[ERROR] Failed to enable all workflows in {repo.name} - skipping push")
        from datetime import datetime, timezone
        error_file = os.path.join(config.out_folder, "workflow_enable_failures.jsonl")
        with open(error_file, "a") as f:
            f.write(json.dumps({
                "id": datapoint["id"],
                "repo_name": repo.name,
                "reason": "failed_to_enable_workflows",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }) + "\n")
        return None

    # Push the corrected repo
    commit_sha = push_repo(repo, credentials, config.benchmark_owner, user_branch_name)

    # If the patch introduced files GitHub rejects, retry from the original
    # revision with only the workflow trigger changes.
    if commit_sha == "LARGE_FILE_ERROR":
        from datetime import datetime, timezone
        error_record = {
            "repo_name": repo.name,
            "id": datapoint["id"],
            "sha_original": datapoint["sha_fail"],
            "branch_name": user_branch_name,
            "reason": "large_files_in_patch_push",
            "action": "retry_without_patch",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

        fallback_file = os.path.join(config.out_folder, "large_patch_fallbacks.jsonl")
        with open(fallback_file, "a") as f:
            f.write(json.dumps(error_record) + "\n")

        print(f"[FALLBACK] ID {datapoint['id']}: retrying push without patch")
        repo.git.reset("--hard", datapoint["sha_fail"])
        repo.git.clean("-fdx")
        copy_and_edit_workflow_file(datapoint, repo)
        commit_sha = push_repo(repo, credentials, config.benchmark_owner, user_branch_name)
        fix_result = None
        if commit_sha == "LARGE_FILE_ERROR":
            skipped_file = os.path.join(config.out_folder, "skipped_large_files.jsonl")
            with open(skipped_file, "a") as output:
                output.write(json.dumps({
                    "id": datapoint["id"],
                    "repo_name": repo.name,
                    "reason": "workflow_only_push_rejected_for_large_files",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }) + "\n")
            print(f"[SKIP] ID {datapoint['id']}: even the workflow-only commit was rejected for large files")
            return None

    # Create initial job identificator with timestamp
    from datetime import datetime, timezone

    # Normalize workflow path to ensure it starts with .github/workflows/
    workflow_path = datapoint.get("workflow_path", "")
    if workflow_path:
        normalized_path = workflow_path.lstrip("/")
        if normalized_path.startswith("github/workflows/"):
            normalized_path = "." + normalized_path
        workflow_path = normalized_path

    job_identificator = {
        "repo_name": repo.name,
        "commit": commit_sha,
        "id": datapoint["id"],
        "sha_original": datapoint["sha_fail"],
        "branch_name": user_branch_name,
        "workflow": workflow_path,
        "pushed_at": datetime.now(timezone.utc).isoformat(),
        "url": "",
        "conclusion": "waiting",
        "patch_applied": fix_result is True,
    }

    print(
        f"[QUEUED] Pushed {repo.name} (ID {datapoint['id']}); "
        "workflow URL and result will be collected during polling"
    )

    return job_identificator


def get_results(job_identificator, config, credentials):
    # We have to make some pause to get result or even url, unless it sees no runs
    repo_name = job_identificator["repo_name"]
    commit_sha = job_identificator["commit"]
    job_url, conclusion, timing_metrics = get_run_data(
        repo_name,
        commit_sha,
        credentials,
        config,
        workflow_path=job_identificator.get("workflow"),
    )

    return job_url, conclusion, timing_metrics


def dataset_to_json(dataset):
    json_list = []
    for item in dataset:
        json_list.append(item)
    
    return json_list


def _load_patch_records(out_folder):
    out_folder = os.path.abspath(out_folder)
    env_patch_file = os.environ.get("CIBENCH_PATCH_FILE") or os.environ.get("GENERATED_PATCHES_PATH")
    patch_candidates = [
        os.path.join(out_folder, "generated_patches.json"),
        os.path.join(out_folder, "preds.json"),
    ]
    if env_patch_file:
        patch_candidates.append(os.path.abspath(env_patch_file))

    existing_patch_files = [path for path in patch_candidates if os.path.exists(path)]
    if not existing_patch_files:
        raise FileNotFoundError(
            "Patch file not found; refusing to push unmodified revisions. Checked: "
            + ", ".join(patch_candidates)
        )

    patch_records = []
    for patch_file in existing_patch_files:
        patch_records.extend(_read_patch_records_from_file(patch_file))
    return patch_records


_prediction_index = {}


def _prediction_offsets(patch_file):
    """Index top-level entries in the pretty-printed preds.json without parsing 3.6 GB."""
    patch_file = os.path.abspath(patch_file)
    file_stat = os.stat(patch_file)
    signature = (file_stat.st_size, file_stat.st_mtime_ns)
    cached = _prediction_index.get(patch_file)
    if cached and cached[0] == signature:
        return cached[1]

    offsets = {}
    with open(patch_file, "rb") as source:
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if data[:2] != b"{\n":
                raise ValueError(f"Expected a pretty-printed JSON object: {patch_file}")
            # Try 2-space indentation first (top-level keys), then fall back to 4-space
            marker = b'\n  "'  # 2 spaces
            cursor = data.find(marker)
            indent_offset = 3  # newline(1) + 2 spaces

            if cursor == -1:
                # Try 4-space indentation
                marker = b'\n    "'  # 4 spaces
                cursor = data.find(marker)
                indent_offset = 5  # newline(1) + 4 spaces

            previous = None
            while cursor != -1:
                key_end = data.find(b'":', cursor + len(marker))
                if key_end == -1 or key_end - cursor > 256:
                    raise ValueError(f"Invalid prediction key near byte {cursor}")
                key = json.loads(data[cursor + indent_offset:key_end + 1])
                value_start = key_end + 2
                next_cursor = data.find(marker, value_start)
                if previous is not None:
                    offsets[previous[0]] = (previous[1], cursor)
                previous = (key, value_start)
                cursor = next_cursor
            if previous is not None:
                closing = data.rfind(b"\n}")
                if closing < previous[1]:
                    raise ValueError(f"Invalid prediction object ending: {patch_file}")
                offsets[previous[0]] = (previous[1], closing)

    _prediction_index[patch_file] = (signature, offsets)
    return offsets


def _load_patch_for_datapoint(out_folder, current_id, sha_fail):
    """Read only this datapoint's patch from preds.json."""
    out_folder = os.path.abspath(out_folder)
    env_patch_file = os.environ.get("CIBENCH_PATCH_FILE") or os.environ.get("GENERATED_PATCHES_PATH")
    patch_files = [os.path.join(out_folder, "generated_patches.json"),
                   os.path.join(out_folder, "preds.json")]
    if env_patch_file:
        patch_files.append(os.path.abspath(env_patch_file))
    existing = [path for path in patch_files if os.path.isfile(path)]
    if not existing:
        return None  # No patch file found - continue without applying patch

    for patch_file in existing:
        if os.path.basename(patch_file) != "preds.json":
            records = _read_patch_records_from_file(patch_file)
        else:
            offsets = _prediction_offsets(patch_file)
            match = next((key for key in (str(current_id), str(sha_fail)) if key in offsets), None)
            if match is None:
                continue
            start, end = offsets[match]
            with open(patch_file, "rb") as source:
                source.seek(start)
                raw = source.read(end - start).strip().rstrip(b",")
            value = json.loads(raw)
            if isinstance(value, dict):
                value.setdefault("id", match)
                value.setdefault("sha_fail", match)
                # Normalize: ensure "diff" field exists (use "patch" if "diff" is missing)
                if "diff" not in value and "patch" in value:
                    value["diff"] = value["patch"]
                records = [value]
            else:
                records = [{"id": match, "sha_fail": match, "diff": str(value or "")}]
        for record in records:
            if ((ids_match(record.get("id"), current_id) or
                 ids_match(record.get("sha_fail"), sha_fail)) and
                    (record.get("diff", "").strip() or record.get("patch", "").strip())):
                return record
    return None


def _read_patch_records_from_file(patch_file):
    with open(patch_file, "r", encoding="utf-8") as f:
        try:
            raw_patches = json.load(f)
        except json.JSONDecodeError:
            print(f"[WARN] Patch file empty or invalid, using empty list: {patch_file}")
            return []

    if isinstance(raw_patches, list):
        return [patch for patch in raw_patches if isinstance(patch, dict)]

    if isinstance(raw_patches, dict):
        patch_records = []
        for key, value in raw_patches.items():
            if isinstance(value, dict):
                patch = dict(value)
                patch.setdefault("id", key)
                patch.setdefault("sha_fail", key)
                # Normalize: ensure "diff" field exists (use "patch" if "diff" is missing)
                if "diff" not in patch and "patch" in patch:
                    patch["diff"] = patch["patch"]
            else:
                patch = {"id": key, "sha_fail": key, "diff": str(value or "")}
            patch_records.append(patch)
        return patch_records

    print(f"[WARN] Unsupported patch file format in {patch_file}: {type(raw_patches).__name__}")
    return []


def _is_corrupt_patch_error(stderr):
    msg = (stderr or "").lower()
    return "corrupt patch" in msg or "no valid patches in input" in msg


def _default_corrupted_patch_results():
    return {
        "definition": {
            "unable_to_apply": (
                "Patch failed `git apply --check --3way` before the benchmark push."
            ),
            "corrupted_patch": (
                "Unable-to-apply patch whose git error contains `corrupt patch` "
                "or `No valid patches in input`."
            ),
        },
        "summary": {
            "unable_to_apply_count": 0,
            "corrupted_patch_count": 0,
        },
        "unable_to_apply": [],
        "corrupted_patches": [],
    }


def _load_corrupted_patch_results(path):
    if not os.path.exists(path):
        return _default_corrupted_patch_results()

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return _default_corrupted_patch_results()

    if not isinstance(data, dict):
        return _default_corrupted_patch_results()

    default = _default_corrupted_patch_results()
    data.setdefault("definition", default["definition"])
    data.setdefault("summary", {})
    data.setdefault("unable_to_apply", [])
    data.setdefault("corrupted_patches", [])
    return data


def _upsert_patch_record(records, record):
    key = (str(record.get("id")), str(record.get("sha_fail")))
    for idx, existing in enumerate(records):
        existing_key = (str(existing.get("id")), str(existing.get("sha_fail")))
        if existing_key == key:
            records[idx] = record
            return
    records.append(record)


def _write_json_atomic(path, data):
    temp_path = f"{path}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(temp_path, path)


def _record_unapplyable_patch(datapoint, patch_data, check, out_folder):
    stderr = (check.stderr or "").strip()
    record = {
        "id": str(datapoint.get("id", "")),
        "repo_owner": datapoint.get("repo_owner", ""),
        "repo_name": datapoint.get("repo_name", ""),
        "sha_fail": datapoint.get("sha_fail", ""),
        "patch_record_id": str(patch_data.get("id", "")),
        "diff_lines": len((patch_data.get("diff") or patch_data.get("patch", "")).splitlines()),
        "returncode": check.returncode,
        "git_error": stderr,
        "is_corrupt_patch_error": _is_corrupt_patch_error(stderr),
    }

    out_folder = os.path.abspath(out_folder)
    preferred_path = os.path.join(out_folder, "corruped_patches.json")
    alias_path = os.path.join(out_folder, "corrupted_patches.json")

    data = _load_corrupted_patch_results(preferred_path)
    _upsert_patch_record(data["unable_to_apply"], record)
    if record["is_corrupt_patch_error"]:
        _upsert_patch_record(data["corrupted_patches"], record)

    data["summary"]["unable_to_apply_count"] = len(data["unable_to_apply"])
    data["summary"]["corrupted_patch_count"] = len(data["corrupted_patches"])

    _write_json_atomic(preferred_path, data)
    _write_json_atomic(alias_path, data)
    print(f"[RECORDED] Corrupted/unapplyable patch details saved to {preferred_path}")


def fix_apply_generated_patch(datapoint, repo_path, repo, out_folder, normalize_ground_truth=False):
    out_folder = os.path.abspath(out_folder)
    current_id  = datapoint["id"]
    sha_fail    = datapoint.get("sha_fail", "")
    sha_success = datapoint.get("sha_success", "")

    # For ground truth with normalization, generate patch directly from git
    if normalize_ground_truth and sha_success:
        print(f"[GROUND_TRUTH] Generating normalized patch: {sha_fail[:12]} -> {sha_success[:12]}")
        try:
            result = subprocess.run(
                ["git", "diff", sha_fail, sha_success],
                cwd=repo_path,
                capture_output=True,
                encoding='utf-8',
                errors='replace',  # Replace invalid UTF-8 bytes with replacement character
                check=True
            )
            normalized_diff = result.stdout

            if not normalized_diff.strip():
                print(f"[WARN] Normalized diff is empty for ID {current_id}")
                return None

            # Create patch_data structure with normalized diff
            patch_data = {
                "diff": normalized_diff,
                "sha_fail": sha_fail,
                "id": current_id
            }
            print(f"[GROUND_TRUTH] Using normalized diff ({len(normalized_diff)} chars)")
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] Failed to normalize ground truth: {e.stderr}")
            return None
    else:
        # For generated patches, load from file as normal
        patch_data = _load_patch_for_datapoint(out_folder, current_id, sha_fail)

        if not patch_data:
            print(f"[INFO] No patch found for ID {current_id} / sha_fail {sha_fail[:12]} - will push without patch")
            return None  # Continue to push without applying patch

    # Sanity check: the patch must have been generated for the same sha_fail
    # that the repo is currently at. If they differ, the diff will not apply.
    patch_sha = patch_data.get("sha_fail", "")
    if patch_sha and sha_fail and patch_sha != sha_fail:
        print(
            f"[INFO] ID {current_id}: patch sha_fail {patch_sha[:12]} does not match "
            f"datapoint sha_fail {sha_fail[:12]} - will push without patch"
        )
        return None  # Continue to push without applying patch

    temp_diff_path = os.path.join(out_folder, f"temp_{current_id}.diff")

    # === WORKFLOW VALIDATION: Filter out invalid workflow changes ===
    # Skip validation for normalized ground truth (already clean)
    # Only validates the SPECIFIC workflow from the dataset (datapoint['workflow_path'])
    # Other workflows in the diff are left as-is
    if normalize_ground_truth:
        # Normalized ground truth is already clean, use as-is
        diff_content = patch_data.get("diff") or patch_data.get("patch", "")
        print(f"[GROUND_TRUTH] Skipping validation for normalized patch")
    else:
        try:
            from .workflow_patch_validator import validate_and_filter_workflow_changes

            print(f"[VALIDATION] Checking for workflow changes in patch for ID {current_id}")
            # Use "patch" field if "diff" doesn't exist
            original_diff = patch_data.get("diff") or patch_data.get("patch", "")
            filtered_diff, validation_report = validate_and_filter_workflow_changes(
                original_diff,
                datapoint
            )

            if validation_report.get('dataset_workflow_in_diff'):
                if validation_report['filtered_diff_modified']:
                    print(f"[VALIDATION] Removed invalid workflow changes for {datapoint.get('workflow_path')}")
                    print(f"[VALIDATION] Dataset workflow will be used as-is (via copy_and_edit_workflow_file)")
                    diff_content = filtered_diff
                else:
                    print(f"[VALIDATION] Workflow changes are valid (formatting-only)")
                    diff_content = filtered_diff
            else:
                # No dataset workflow in diff, use original
                diff_content = original_diff

        except ImportError:
            print("[WARN] Workflow validator not available, skipping validation")
            diff_content = patch_data.get("diff") or patch_data.get("patch", "")
        except Exception as e:
            print(f"[WARN] Workflow validation failed: {e}, using original diff")
            import traceback
            traceback.print_exc()
            diff_content = patch_data.get("diff") or patch_data.get("patch", "")

    # Write patch to temp file
    # Ensure trailing newline — git apply requires it; missing \n → "corrupt patch"
    if not diff_content.endswith("\n"):
        diff_content += "\n"

    with open(temp_diff_path, "w", encoding="utf-8") as f:
        f.write(diff_content)

    # Pre-check patch validity
    # Try with --3way to handle formatting differences and fuzzy matching
    # This may pull some files from history but helps with reformatted code
    check = subprocess.run(
        ["git", "apply", "--check", "--3way", temp_diff_path],
        cwd=repo_path,
        capture_output=True,
        text=True
    )

    if check.returncode != 0:
        print(f"[INFO] Patch for ID {current_id} failed `git apply --check --3way` - will push without patch")
        print(f"[DEBUG] Git Error:\n{check.stderr.strip()}")
        _record_unapplyable_patch(datapoint, patch_data, check, out_folder)
        # Numbered lines so "corrupt patch at line N" can be pinpointed
        diff_lines = (patch_data.get("diff") or patch_data.get("patch", "")).splitlines()
        print(f"[DEBUG] Patch ({len(diff_lines)} lines):")
        for lineno, line in enumerate(diff_lines, 1):
            print(f"  {lineno:4d} | {line}")
        os.remove(temp_diff_path)
        return None  # Continue to push without applying patch

    # Apply patch if valid
    try:
        # Use --3way to handle formatting differences
        # May pull some files from history but necessary for reformatted code
        subprocess.run(
            ["git", "apply", "--3way", temp_diff_path],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True
        )

        # Check for unmerged files (conflicts)
        conflicts = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=U"],
            cwd=repo_path,
            capture_output=True,
            text=True
        )

        if conflicts.stdout.strip():
            conflicted_files = conflicts.stdout.strip().split('\n')
            print(f"[INFO] Patch for ID {current_id} created conflicts in: {', '.join(conflicted_files)}")
            print(f"[DEBUG] Attempting to abort conflicted merge...")
            # Reset to clean state
            subprocess.run(["git", "merge", "--abort"], cwd=repo_path, capture_output=True)
            subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=repo_path, capture_output=True)
            print(f"[INFO] Patch rejected due to merge conflicts - will push without patch")
            os.remove(temp_diff_path)
            return None  # Continue to push without applying patch

        print(f"[SUCCESS] Applied patch for ID {current_id}")
        os.remove(temp_diff_path)
        return True

    except subprocess.CalledProcessError as e:
        print(f"[INFO] Failed to apply patch for ID {current_id} - will push without patch")
        print(f"[DEBUG] {e.stderr}")
        # Clean up any partial application
        subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=repo_path, capture_output=True)
        if os.path.exists(temp_diff_path):
            os.remove(temp_diff_path)
        return None  # Continue to push without applying patch


def ids_match(a, b) -> bool:
    # If same type, just compare directly
    if type(a) is type(b):
        return a == b

    # If types differ, handle int<->str specifically
    if isinstance(a, int) and isinstance(b, str):
        return str(a) == b.strip()
    if isinstance(a, str) and isinstance(b, int):
        return a.strip() == str(b)

    # Fallback for weird cases – you can decide to be stricter here
    return False

def fix_apply_ground_truth_patch(datapoint, repo_path, repo, out_folder):
    """Apply ground truth patch (wrapper for fix_apply_generated_patch with normalize_ground_truth=True)."""
    return fix_apply_generated_patch(
        datapoint,
        repo_path,
        repo,
        out_folder,
        normalize_ground_truth=True,
    )


def fix_validate_ground_truth(datapoint, repo_path, repo, out_folder):
    """Reset the repo to sha_success to validate that the ground truth commit passes CI.

    Instead of applying a diff, this checks out the entire sha_success state.
    If CI passes, the ground truth (sha_fail -> sha_success) is confirmed valid.
    If CI fails, the ground truth for this instance is unreliable.
    """
    sha_success = datapoint.get("sha_success", "")
    sha_fail = datapoint.get("sha_fail", "")
    current_id = datapoint["id"]

    if not sha_success:
        print(f"[SKIP] ID {current_id}: no sha_success in dataset")
        return None

    print(f"[VALIDATE] ID {current_id}: resetting to sha_success {sha_success[:12]}")

    try:
        repo.git.fetch("origin", sha_success)
    except Exception:
        try:
            repo.git.fetch("upstream", sha_success)
        except Exception as e:
            print(f"[ERROR] ID {current_id}: could not fetch sha_success {sha_success[:12]}: {e}")
            return None

    try:
        repo.git.reset("--hard", sha_success)
        repo.git.clean("-fdx")
        print(f"[VALIDATE] ID {current_id}: repo now at sha_success {sha_success[:12]}")
        return True
    except Exception as e:
        print(f"[ERROR] ID {current_id}: could not reset to sha_success: {e}")
        return None
