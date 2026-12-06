import os
import json
import subprocess
import sys
import math
import re
import yaml
import time
from pathlib import Path
import demjson3
from dotenv import load_dotenv
from typing import List, Dict, Any, Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import JsonOutputParser

from utilities.model_token_limits import get_prompt_token_budget, get_fl_chunk_threshold
from utilities.load_config import load_config
from utilities.snippet_extractor import extract_snippet_from_line_range, find_line_range
from utilities.symbols_outline import build_outline, format_outline
from utilities.chunking_logic import chunk_log_by_tokens, chunk_lines_with_overlap, estimate_tokens
from utilities.model_token_limits import is_large_context_model
from utilities.tracked_llm import TrackedLLM


load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

api_key = os.getenv("OPENAI_API_KEY")


class FaultLocalization:
    def __init__(
        self,
        sha_fail: str,
        repo_path: str,
        error_logs: dict,
        workflow: str,
        llm: ChatOpenAI,
        model_name: Optional[str] = None,
        changed_files_info: Optional[dict] = None,
    ):
        """
        FaultLocalization agent.

        changed_files_info format (from collect_changed_files_for_fail_and_parent):
        {
          "sha_fail": "<sha_fail>",
          "changed_files": [
            {
              "commit": "<commit_sha>",
              "file_path": "<path/to/file>",
              "diff": "<unified diff>",
            },
            ...
          ]
        }
        """
        # Unpack OmegaConf + project root if your loader returns a tuple
        cfg_result = load_config()
        if isinstance(cfg_result, tuple) and len(cfg_result) == 2:
            self.config, self.project_root = cfg_result
        else:
            self.config, self.project_root = cfg_result, None

        self.error_logs = error_logs or {}
        self.changed_files_info = changed_files_info or {"changed_files": []}

        # Use correct defaults/types
        self.error_context = self.error_logs.get("error_context", [])         # list
        self.error_types = self.error_logs.get("error_types", [])             # list

        # Handle both singular/plural to be robust
        self.failed_jobs = self.error_logs.get(
            "failed_jobs",
            self.error_logs.get("failed_job", []),
        )  # list

        # Fix tuple-as-key bug
        self.relevant_files = self.error_logs.get("relevant_files", [])       # list

        self._has_checked_out = False
        self.workflow = workflow
        self.repo_path = repo_path
        self.failed_commit = sha_fail
        self.id = self.error_logs.get("id", "")

        self.model_name = model_name
        # Wrap LLM with tracking
        self.llm = TrackedLLM(llm, model_name=model_name, module="fault_localization") if llm else None

        self.parser = JsonOutputParser()

    # ------------------------------------------------------------------ #
    # Public entry
    # ------------------------------------------------------------------ #

    def run(self) -> Dict:
        try:
            self._force_clean_and_checkout(self.failed_commit)
            self._checkout_failed_commit_once()
            self._ensure_repo_at_commit(self.failed_commit, require_clean=True)

            print("[Step 1] Running File Selection...")
            suspecious_files = self.select_suspecious_files()
            print("[Step 2] Running final fault localization...")
            result = self._final_fault_localization(suspecious_files)
            result["id"] = self.id
            return result

        except ValueError as e:
            # Catch unpacking errors specifically
            if "unpack" in str(e):
                print(f"[ERROR] Unpacking error in fault localization: {e}")
                import traceback
                traceback.print_exc()
            base_dir = os.path.join(
                self.config["exception_dir"],
                "interrupted_fault_localization",
            )
            os.makedirs(base_dir, exist_ok=True)
            filepath = os.path.join(base_dir, f"{self.failed_commit}_bug.json")
            error_info = {
                "sha_fail": self.failed_commit,
                "id": self.id,
                "error": str(e),
                "tool": "FaultLocalization",
                "fault_localization_data": []
            }
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(error_info, f, indent=4)
            return error_info

        except Exception as e:
            base_dir = os.path.join(
                self.config["exception_dir"],
                "interrupted_fault_localization",
            )
            os.makedirs(base_dir, exist_ok=True)
            filepath = os.path.join(base_dir, f"{self.failed_commit}_bug.json")
            error_info = {
                "sha_fail": self.failed_commit,
                "id": self.id,
                "error": str(e),
                "tool": "FaultLocalization",
                "fault_localization_data": []  # Empty array for consistency
            }
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(error_info, f, indent=4)
            return error_info

    # ------------------------------------------------------------------ #
    # Git helpers
    # ------------------------------------------------------------------ #

    def _checkout_failed_commit_once(self):
        try:
            subprocess.run(
                ["git", "checkout", self.failed_commit],
                cwd=self.repo_path,
                check=True,
                capture_output=True,
            )
            self._has_checked_out = True
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Git checkout failed: {e.stderr.decode()}")
    
    def _force_clean_and_checkout(self, sha: str) -> None:
        """Hard reset, remove untracked files/dirs, and detach-checkout the exact sha."""
        def _run(args: list[str]) -> subprocess.CompletedProcess:
            return subprocess.run(
                ["git", *args],
                cwd=self.repo_path,
                check=True,
                capture_output=True,
                text=True,
            )

        # Make sure we are in a repo
        _run(["rev-parse", "--is-inside-work-tree"])

        # 1) Discard local changes
        _run(["reset", "--hard"])

        # 2) Remove untracked files/dirs (keeps ignored files)
        _run(["clean", "-fd"])

        # If you ALSO want to remove ignored files (like .venv, build artifacts), use:
        # _run(["clean", "-fdx"])

        # 3) Checkout the exact commit in detached HEAD
        _run(["checkout", "--detach", sha])

        # 4) Verify exact sha + clean tree
        head = _run(["rev-parse", "HEAD"]).stdout.strip()
        if head != sha:
            raise RuntimeError(f"Repo HEAD mismatch after checkout. expected={sha} got={head}")

        status = _run(["status", "--porcelain"]).stdout.strip()
        if status:
            raise RuntimeError(
                f"Working tree not clean after force clean at {sha}.\n{status}"
            )

    def _ensure_repo_at_commit(self, sha: str, *, require_clean: bool = False) -> None:
        """Ensure repo HEAD is exactly at sha. Optionally require clean working tree."""
        def _run(args: list[str]) -> subprocess.CompletedProcess:
            return subprocess.run(
                ["git", *args],
                cwd=self.repo_path,
                check=True,
                capture_output=True,
                text=True,
            )

        # 1) Verify HEAD
        head = _run(["rev-parse", "HEAD"]).stdout.strip()
        if head != sha:
            # Force checkout to the exact sha
            _run(["checkout", "--detach", sha])
            head2 = _run(["rev-parse", "HEAD"]).stdout.strip()
            if head2 != sha:
                raise RuntimeError(f"Repo HEAD mismatch after checkout. expected={sha} got={head2}")

        # 2) Optionally verify clean working tree
        if require_clean:
            status = _run(["status", "--porcelain"]).stdout.strip()
            if status:
                raise RuntimeError(
                    f"Working tree not clean at {sha}. "
                    f"Refusing to proceed because files may not match the commit.\n{status}"
                )

    # ------------------------------------------------------------------ #
    # Suspicious file selection
    # ------------------------------------------------------------------ #

    def select_suspecious_files(self) -> List[Dict[str, Any]]:
        """
        1) Start from log_analyzer `relevant_files` (filtered by extension).
        2) Add extra files from `changed_files_info["changed_files"]` if the LLM
        says the diff is suspicious for the failed jobs.

        OPTIMIZED: Batches multiple files together in one LLM call instead of
        one call per file, significantly reducing time and token usage.

        Returns a list of dicts that at least contain "file" so that
        _final_fault_localization can resolve paths.
        """
        suspecious_files: List[Dict[str, Any]] = []

        print(f"[Selector] Starting with {len(self.relevant_files)} relevant files from error logs")

        # 1) Relevant files from error_logs
        files_from_logs = 0

        for item in self.relevant_files:
            file_path = (item.get("file") or item.get("path") or "").strip()
            if not file_path:
                continue

            # Skip URLs (bug: log analyzer sometimes extracts URLs)
            if file_path.startswith(('http://', 'https://', 'ftp://')):
                print(f"[Selector] Skipping '{file_path}' - URL not a file path")
                continue

            # Skip only .github/ directory files (CI workflow files)
            if file_path.startswith('.github/'):
                print(f"[Selector] Skipping '{file_path}' - CI workflow file in .github/")
                continue

            # Skip generated/build files (huge files that shouldn't be analyzed)
            generated_patterns = [
                '_next/static/',  # Next.js build
                '/dist/',         # Build output
                '/build/',        # Build output
                '/out/',          # Build output
                '.min.js',        # Minified JS
                '.bundle.js',     # Bundled JS
                '.chunk.js',      # Webpack chunks
                '/node_modules/', # Dependencies
                '/vendor/',       # Dependencies
                '/.venv/',        # Virtual env
                '/venv/',         # Virtual env
            ]
            if any(pattern in file_path for pattern in generated_patterns):
                print(f"[Selector] Skipping '{file_path}' - Generated/build file")
                continue

            suspecious_files.append({"file": file_path})
            files_from_logs += 1
            print(f"[Selector] Added from error log: {file_path}")

        print(f"[Selector] Added {files_from_logs} file(s) from error logs after filtering")

        # Build a set of already-selected file paths from suspecious_files
        seen_paths: set[str] = set()
        for entry in suspecious_files:
            p = (entry.get("file") or entry.get("path") or "").strip()
            if p:
                seen_paths.add(p)

        # 2) Changed files from changed_files_info
        changed_files_list = self.changed_files_info.get("changed_files", []) or []
        if not changed_files_list:
            return suspecious_files

        candidates = []
        for item in changed_files_list:
            file_path = (item.get("file_path") or "").strip()
            if not file_path or file_path in seen_paths:
                continue

            # Skip URLs
            if file_path.startswith(('http://', 'https://', 'ftp://')):
                continue

            # Skip only .github/ directory files (CI workflow files)
            if file_path.startswith('.github/'):
                continue

            # Skip generated/build files (huge files that shouldn't be analyzed)
            generated_patterns = [
                '_next/static/',  # Next.js build
                '/dist/',         # Build output
                '/build/',        # Build output
                '/out/',          # Build output
                '.min.js',        # Minified JS
                '.bundle.js',     # Bundled JS
                '.chunk.js',      # Webpack chunks
                '/node_modules/', # Dependencies
                '/vendor/',       # Dependencies
                '/.venv/',        # Virtual env
                '/venv/',         # Virtual env
            ]
            if any(pattern in file_path for pattern in generated_patterns):
                print(f"[Selector] Skipping '{file_path}' - Generated/build file")
                continue

            candidates.append({
                "file_path": file_path,
                "diff": item.get("diff", "")
            })

        if not candidates:
            return suspecious_files

        # Batch files together for efficient LLM processing
        failed_jobs_text = json.dumps(self.failed_jobs, indent=2, ensure_ascii=False)
        suspicious_results = self._batch_analyze_suspicious_files(candidates, failed_jobs_text)

        # Add suspicious files to the result
        for file_path in suspicious_results:
            suspecious_files.append({"file": file_path})
            seen_paths.add(file_path)

        print(f"[Selector] TOTAL SELECTED: {len(suspecious_files)} file(s) ({files_from_logs} from error logs + {len(suspicious_results)} from changed files)")
        return suspecious_files

    def _batch_analyze_suspicious_files(
        self,
        candidates: List[Dict[str, str]],
        failed_jobs_text: str
    ) -> List[str]:
        """
        Batch analyze multiple files in one LLM call for efficiency.

        Args:
            candidates: List of dicts with "file_path" and "diff"
            failed_jobs_text: JSON string of failed jobs

        Returns:
            List of file paths that are suspicious
        """
        if not candidates:
            return []

        # Estimate tokens and create batches based on model limits
        max_tokens = get_prompt_token_budget(self.model_name or "gpt-4")
        prompt_overhead = 3500 + estimate_tokens(failed_jobs_text)

        # Available tokens for file content
        available_for_files = max_tokens - prompt_overhead

        # Conservative batching: use 50% of available for batch
        available_tokens = int(available_for_files * 0.5)

        # Max tokens per file chunk: 25% of available (more conservative)
        max_file_tokens = int(available_for_files * 0.25)

        # Absolute maximum: skip files > 300K tokens (too large to analyze)
        ABSOLUTE_MAX_FILE_SIZE = 300_000

        print(f"[Selector] Token limits: batch={available_tokens:,}, chunk={max_file_tokens:,}, max_file={ABSOLUTE_MAX_FILE_SIZE:,}")

        batches = []
        current_batch = []
        current_batch_tokens = 0

        for candidate in candidates:
            file_tokens = estimate_tokens(candidate["file_path"] + candidate["diff"])

            # Skip files that are impossibly large (> 300K tokens)
            if file_tokens > ABSOLUTE_MAX_FILE_SIZE:
                print(f"[Selector] Skipping HUGE file ({file_tokens:,} tokens, exceeds {ABSOLUTE_MAX_FILE_SIZE:,}): {candidate['file_path']}")
                continue

            # If file is too large, split into chunks
            if file_tokens > max_file_tokens:
                print(f"[Selector] Chunking large file ({file_tokens:,} tokens): {candidate['file_path']}")

                # Split diff by lines
                diff_lines = candidate["diff"].splitlines(keepends=True)
                total_lines = len(diff_lines)

                # Calculate chunks needed - add 20% safety margin
                num_chunks = int((file_tokens / max_file_tokens) * 1.2) + 1
                lines_per_chunk = max(50, total_lines // num_chunks)

                chunk_num = 1
                for i in range(0, total_lines, lines_per_chunk):
                    chunk_lines = diff_lines[i:i + lines_per_chunk]
                    chunk_diff = "".join(chunk_lines)

                    chunk_candidate = {
                        "file_path": f"{candidate['file_path']} [chunk {chunk_num}/{num_chunks}]",
                        "diff": chunk_diff
                    }
                    chunk_tokens = estimate_tokens(chunk_candidate["file_path"] + chunk_candidate["diff"])

                    # Skip chunk if still too large (safety check)
                    if chunk_tokens > max_file_tokens:
                        print(f"[Selector] Skipping chunk {chunk_num} ({chunk_tokens:,} tokens, still too large)")
                        chunk_num += 1
                        continue

                    # Add chunk to batch or start new batch
                    if current_batch and (current_batch_tokens + chunk_tokens > available_tokens):
                        batches.append(current_batch)
                        current_batch = []
                        current_batch_tokens = 0

                    current_batch.append(chunk_candidate)
                    current_batch_tokens += chunk_tokens
                    chunk_num += 1

                continue

            # If adding this file exceeds limit, start new batch
            if current_batch and (current_batch_tokens + file_tokens > available_tokens):
                batches.append(current_batch)
                current_batch = []
                current_batch_tokens = 0

            current_batch.append(candidate)
            current_batch_tokens += file_tokens

        # Add the last batch
        if current_batch:
            batches.append(current_batch)

        print(f"[Selector] Analyzing {len(candidates)} files in {len(batches)} batch(es)")

        suspicious_files = []
        for batch_idx, batch in enumerate(batches, 1):
            try:
                files_section = "\n\n".join([
                    f"FILE {i+1}: {item['file_path']}\n"
                    f"DIFF:\n{item['diff']}\n"
                    f"{'='*60}"
                    for i, item in enumerate(batch)
                ])

                prompt = f"""You are a **Suspicious File Selector** for CI failures.

Goal:
Given multiple files with their diffs from a failed commit and the CI failed jobs description,
determine which files' changes are likely responsible for (or closely related to) the CI failure.
Only mark a file as suspicious if you have strong evidence that the code changes in the diff
are the reason for the failed jobs. Do not speculate.

Return **only** a JSON object with this exact schema:

{{
  "suspicious_files": ["file_path1", "file_path2", ...]
}}

The "suspicious_files" array should contain ONLY the file paths of files that are suspicious.
If no files are suspicious, return an empty array: {{"suspicious_files": []}}

Hard rules:
- Do NOT add markdown fences (no ```json, no ```).
- Do NOT add extra keys, comments, or explanation.
- Do NOT add surrounding text before or after the JSON.
- Return a single valid JSON object only.

========================================
FAILED JOBS (CI context):
{failed_jobs_text}

========================================
FILES TO ANALYZE:

{files_section}
========================================
"""

                raw_response = self.llm.invoke(prompt).content.strip()

                # Clean response
                if raw_response.startswith("```"):
                    raw_response = raw_response.strip("` \n")
                    if raw_response.startswith("json"):
                        raw_response = raw_response[4:].strip()

                try:
                    parsed = json.loads(raw_response)
                except json.JSONDecodeError:
                    parsed = demjson3.decode(raw_response)

                if isinstance(parsed, dict):
                    batch_suspicious = parsed.get("suspicious_files", [])
                    if isinstance(batch_suspicious, list):
                        suspicious_files.extend(batch_suspicious)
                        print(f"[Selector] Batch {batch_idx}/{len(batches)}: {len(batch_suspicious)} suspicious file(s)")
                    else:
                        print(f"[Selector] Batch {batch_idx}/{len(batches)}: Invalid response format")
                else:
                    print(f"[Selector] Batch {batch_idx}/{len(batches)}: Response not a dict")

            except Exception as e:
                print(f"[Selector] Error analyzing batch {batch_idx}/{len(batches)}: {e}")

        print(f"[Selector] Total suspicious files found: {len(suspicious_files)}")
        return suspicious_files


    # ------------------------------------------------------------------ #
    # Final fault localization over selected files
    # ------------------------------------------------------------------ #

    def _final_fault_localization(self, suspecious_files: list) -> Dict[str, Any]:
        print("[Tool] read_error_file called")

        fault_localization: List[Dict[str, Any]] = []
        for item in suspecious_files:
            file_path = (item.get("file") or item.get("path") or "").strip()
            if not file_path:
                continue

            # Skip only .github/ directory files (CI workflow files)
            if file_path.startswith('.github/'):
                print(f"[FL] Skipping '{file_path}' - CI workflow file")
                continue

            # Skip generated/build files (huge files that shouldn't be analyzed)
            generated_patterns = [
                '_next/static/',  # Next.js build
                '/dist/',         # Build output
                '/build/',        # Build output
                '/out/',          # Build output
                '.min.js',        # Minified JS
                '.bundle.js',     # Bundled JS
                '.chunk.js',      # Webpack chunks
                '/node_modules/', # Dependencies
                '/vendor/',       # Dependencies
                '/.venv/',        # Virtual env
                '/venv/',         # Virtual env
            ]
            if any(pattern in file_path for pattern in generated_patterns):
                print(f"[FL] Skipping '{file_path}' - Generated/build file")
                continue

            resolved = self.find_full_file_path(file_path)
            if resolved["status"] != "found":
                print(f"[WARN] Could not resolve path for {file_path}")
                continue

            full_file_path = resolved["full_path"]
            # Use the correct relative path from resolution, not the original file_path
            file_path = resolved.get("relative_path", file_path)

            content = self._read_file_content(full_file_path)
            if not content:
                continue

            file_type = self.detect_file_type(file_path)
            outline = build_outline(content) if file_type == "python" else ""
            numbered_full_content = self._numbered_file_content(content)

            chunks = self._chunk_file(numbered_full_content)

            num_chunks = len(chunks)

            # Per-chunk strict FL
            all_faults: List[Dict[str, Any]] = []
            print(f"[FL] Analyzing file: {full_file_path} ({num_chunks} chunks)")
            for idx, ch in enumerate(chunks):
                file_summary = (
                    f"File: {file_path}\n"
                    f"Full Path: {full_file_path}\n\n"
                    f"**File Outline (symbol → [start–end] lines)**\n{outline}\n\n"
                    f"File Type: {file_type}\n"
                    f"Chunk index: {idx+1} of {num_chunks}\n"
                    f"Chunk lines ({ch['valid_start']}–{ch['valid_end']}):\n\n"
                    f"```{file_type}\n{ch['content']}\n```"
                )

                faults = self.fault_localization_based_on_ci_log(
                    file_path=file_path,
                    full_file_path=full_file_path,
                    file_summary=file_summary,
                    valid_start=ch["valid_start"],
                    valid_end=ch["valid_end"],
                    original_content=content,
                    chunk_idx=idx,
                    num_chunks=num_chunks,
                    faults=all_faults,
                    outline=outline,
                    chunk=ch["content"]
                )

                if faults:
                    all_faults.extend(faults)
            
            if all_faults:
                fault_localization.append(
                    {
                        "file_path": file_path,
                        "full_file_path": full_file_path,
                        "faults": all_faults,
                    }
                )

        results = {
            "sha_fail": self.failed_commit,
            "fault_localization_data": fault_localization,
        }

        return results

    # ------------------------------------------------------------------ #
    # Core FL for one chunk
    # ------------------------------------------------------------------ #
    
    def prompt_for_fault_localization(
    self,
    *,
    file_summary: str,
    valid_start: int,
    valid_end: int,
    faults: list,
    ) -> str:
        """
        Build the strict fault-localization prompt for a single (sub)chunk.

        - file_summary: includes file metadata + outline + the code chunk (already fenced).
        - valid_start/valid_end: absolute (file-level) line numbers for this chunk window.
        - faults: previously detected faults (used only to avoid duplicates).
        """
        return f"""
You are a **Strict Fault Localization Agent**.

⚠️ CRITICAL: Your response must be ONLY valid JSON - a JSON array. Do NOT write any text before or after the JSON. Do NOT use markdown code fences. Do NOT add comments. Just the JSON array.

Your task:
Given a numbered source-code CHUNK, CI error context, workflow jobs, and a file outline,
identify **ALL distinct faults** in THIS chunk that are relevant to the CI failures. Analysis each line of code based CI error context and failed jobs to detect faults.

IMPORTANT:
• Do NOT stop after the first fault.
• Do NOT speculate beyond the shown lines.
• Do NOT expand scope beyond numeric containment rules.
• Output **valid JSON only** (array or empty array). No prose, no markdown, no explanation.

==============================================================================
INPUT
------------------------------------------------------------------------------
SOURCE CODE (numbered lines; 1-based) with Outline:
{file_summary}

Each outline entry contains:
- kind: "func" | "class" | "import_block" | "const"
- name
- start
- end

FAILED JOBS:
{self.failed_jobs}

ERROR CONTEXT FROM CI LOGS:
{json.dumps(self.error_context, indent=2, ensure_ascii=False)}

ERROR TYPES:
{json.dumps(self.error_types, indent=2, ensure_ascii=False)}

RELEVANT FILES FROM LOGS:
{json.dumps(self.relevant_files, indent=2, ensure_ascii=False)}

CHUNK WINDOW: lines {valid_start}–{valid_end}

==============================================================================
CORE DETECTION RULES
------------------------------------------------------------------------------

R1. Exhaustive Fault Detection (MANDATORY)
- Scan EVERY line from {valid_start}–{valid_end}.
- Add EVERY distinct fault that directly explains CI failures
- Continue scanning even after finding a valid fault.

R2. Evidence-Only Rule
- Every fault MUST be directly supported by:
  • CI log message OR
  •reason of the failure of given failed jobs
- No speculative or “possible” issues.

R3. Code Verification
- Each fault must be observable in this chunk OR
  provably absent (e.g., missing import or symbol).
- If CI claims something missing, confirm absence here.

R4. Pre-existing Issues Rule
- If this file appears in RELEVANT FILES FROM LOGS, you MUST localize faults in it
- Do NOT skip localization because the file wasn't changed in this commit
- Linter/formatter errors can appear in unchanged files when CI rules change
- Localize ALL errors that caused the CI failure, even in unchanged files

==============================================================================
OUTLINE-BASED SCOPE CLASSIFICATION (STRICT — NUMERIC ONLY)
------------------------------------------------------------------------------

Numeric containment definition:
An outline entry CONTAINS [s,e] IFF entry.start <= s AND e <= entry.end

Apply rules IN ORDER. First match wins.

1) import_block
   If [s,e] is inside an outline entry with kind == "import_block"

2) method
   If [s,e] is inside an outline entry with kind == "func"

3) class
   If [s,e] is inside an outline entry with kind == "class"
   AND NOT inside any func entry

4) line (DEFAULT)
   If [s,e] is not inside ANY outline entry

- NEVER infer ownership.
- NEVER expand line_range to outline boundaries.
- NEVER escalate scope.

==============================================================================
DECORATOR RULE (CRITICAL)
------------------------------------------------------------------------------
- Decorator lines are OUTSIDE a function unless their line number
  is numerically inside func.start–func.end.
- If decorator line < func.start → fault_localization_level MUST be "line".

==============================================================================
FAULT OBJECT REQUIREMENTS (HARD)
------------------------------------------------------------------------------

For EACH fault, "reason" MUST include ALL THREE:

1) WHAT
   - Exact issue description.
   - Cite CI message or rule code explicitly.

2) FIX
   - Concrete imperative fix.
   - Example: "Add missing import X", "Remove unused variable Y".

3) WHERE
   - Exact line numbers in THIS chunk.
   - Allowed formats ONLY:
       • Fault at line N
       • Fault at lines N–M
       • Fault at line N (and line K)

If you cannot name exact line numbers → DO NOT return the fault.

==============================================================================
LINE RANGE RULES (CRITICAL)
------------------------------------------------------------------------------
- "line_range" MUST be an array of EXACTLY 2 integers: [start, end]
- For a single line fault at line N: return [N, N] (NOT [N])
- For multi-line fault from line A to B: return [A, B]
- Both start and end MUST be within {valid_start}–{valid_end}
- Use displayed line numbers as integers (no leading zeros)
- NEVER return single-element arrays like [4] - always [4, 4]

==============================================================================
FAULT MERGING RULE
------------------------------------------------------------------------------
- Only merge faults if:
  • Same underlying issue AND
  • Same outline element AND
  • Same fix.
- Otherwise, return separate objects.

==============================================================================
OUTPUT CONTRACT (STRICT)
------------------------------------------------------------------------------
⚠️ YOUR ENTIRE RESPONSE MUST BE VALID JSON - NOTHING ELSE!

Return ONLY:
- []  (if no new faults), OR
- A JSON array of objects (example below):

[
  {{
    "line_range": [start, end],  // MUST be 2 integers: [N, N] for single line, [A, B] for range
    "reason": "...",
    "issue_type": "formatting | linting | type_error | runtime_error | test_failure | dependency_error | docstring | complexity | other",
    "fault_localization_level": "line | method | class | import_block"
  }}
]

EXAMPLE OUTPUT:
// Single line fault at line 42:
{{"line_range": [42, 42], "reason": "...", "issue_type": "...", "fault_localization_level": "..."}}

// Multi-line fault from line 10 to 15:
{{"line_range": [10, 15], "reason": "...", "issue_type": "...", "fault_localization_level": "..."}}

HARD RULES:
• No text before the JSON array
• No text after the JSON array
• No markdown code fences (no ```)
• No comments inside JSON
• No trailing commas
• Just pure, valid JSON

==============================================================================
FINAL CHECK
------------------------------------------------------------------------------
- All faults in this chunk are included
- No speculation
- Numeric containment strictly respected
- Exact line numbers cited
- Valid JSON only
""".strip()
                            
    def fault_localization_based_on_ci_log(
    self,
    *,
    file_path: str,
    full_file_path: str,
    file_summary: str,
    valid_start: int,
    valid_end: int,
    original_content: str,
    chunk_idx: int,
    num_chunks: int,
    faults: list,
    outline: List[Dict[str, Any]],
    chunk: str,
    ) -> list:
        fault_locations: List[Dict[str, Any]] = []
        token_limit = get_prompt_token_budget(self.model_name)

        prompt = self.prompt_for_fault_localization(
            file_summary=file_summary,
            valid_start=valid_start,
            valid_end=valid_end,
            faults=faults,
        )

        print(f"[Chunk {chunk_idx+1}/{num_chunks}] Analyzing lines {valid_start}-{valid_end}...")

        def _invoke_and_parse(p: str):
            raw_response = self.llm.invoke([HumanMessage(content=p)]).content.strip()

            # Aggressive cleaning for DeepSeek and other models
            # 1. Remove markdown code fences
            if raw_response.startswith("```"):
                raw_response = raw_response.strip("` \n")
                if raw_response.startswith("json"):
                    raw_response = raw_response[4:].strip()

            # 2. Try to extract JSON if there's text before/after
            # Look for [ or { at the start of JSON
            import re
            json_match = re.search(r'(\[.*\]|\{.*\})', raw_response, re.DOTALL)
            if json_match:
                raw_response = json_match.group(1).strip()

            try:
                parsed = json.loads(raw_response)
            except json.JSONDecodeError as e:
                # Try demjson3 as fallback
                try:
                    parsed = demjson3.decode(raw_response)
                except Exception as demjson_error:
                    # Log first 500 chars of response for debugging
                    print(f"[FL Debug] JSON parse failed. Response preview:")
                    print(f"  First 300 chars: {raw_response[:300]}")
                    print(f"  Last 100 chars: {raw_response[-100:]}")
                    # Return empty instead of raising to continue processing
                    return []

            if not isinstance(parsed, list) or not parsed:
                return []
            return parsed

        model_for_count = self.model_name or "gpt-4o-mini"

        # -----------------------------
        # Case 1: prompt fits -> normal path
        # -----------------------------
        if estimate_tokens(prompt, model=model_for_count) <= token_limit:
            try:
                parsed_result = _invoke_and_parse(prompt)
            except Exception as e:
                self._save_fault_localization_error(
                    self.failed_commit,
                    e,
                    tool_name="fault_localization_based_on_ci_log",
                    prompt_name="llm_invocation",
                )
                print(f"[Chunk {chunk_idx}] LLM invocation error: {e}")
                return []
        else:
            # -----------------------------
            # Case 2: prompt too big -> subchunk the PROVIDED chunk only
            # sub_lines = (n_lines // 2) + 50 ; overlap stays 50
            # -----------------------------
            n_lines = len((chunk or "").splitlines())
            sub_lines = max(1, (n_lines // 2) + 50)

            print(
                f"[Chunk {chunk_idx+1}] Prompt too large "
                f"({estimate_tokens(prompt, model=model_for_count)} > {token_limit}). "
                f"Sub-chunking chunk content: {n_lines} lines -> {sub_lines} lines/chunk with 50 overlap."
            )

            subchunks = chunk_lines_with_overlap(
                chunk,
                lines_per_chunk=sub_lines,
                overlap=50,
            )

            parsed_result = []

            for sub_i, (sub_start_1b, sub_end_1b, sub_text) in enumerate(subchunks):
                # sub_start_1b/sub_end_1b are line numbers *within this chunk* (1-based)
                abs_start = (valid_start - 1) + sub_start_1b
                abs_end = (valid_start - 1) + sub_end_1b

                sub_file_summary = (
                    f"File: {file_path}\n"
                    f"Full Path: {full_file_path}\n\n"
                    f"**File Outline (symbol → [start–end] lines)**\n{outline}\n\n"
                    f"Chunk index: {chunk_idx+1} of {num_chunks} (sub {sub_i+1} of {len(subchunks)})\n"
                    f"Chunk lines ({abs_start}–{abs_end}):\n\n"
                    f"```text\n{sub_text}\n```"
                )

                sub_prompt = self.prompt_for_fault_localization(
                    file_summary=sub_file_summary,
                    valid_start=abs_start,
                    valid_end=abs_end,
                    faults=faults,
                )

                if estimate_tokens(sub_prompt, model=model_for_count) > token_limit:
                    print(
                        f"[Chunk {chunk_idx+1}] Skipping subchunk {sub_i+1}: "
                        f"prompt still too large ({estimate_tokens(sub_prompt, model=model_for_count)} > {token_limit})."
                    )
                    continue

                try:
                    sub_parsed = _invoke_and_parse(sub_prompt)
                except Exception as e:
                    self._save_fault_localization_error(
                        self.failed_commit,
                        e,
                        tool_name="fault_localization_based_on_ci_log",
                        prompt_name="llm_invocation_subchunk",
                    )
                    print(f"[Chunk {chunk_idx+1}] Subchunk LLM error: {e}")
                    continue

                parsed_result.extend(sub_parsed)

            if not parsed_result:
                print(f"[Chunk {chunk_idx}] No faults found.")
                return []

        # -----------------------------
        # Process parsed_result (unchanged)
        # -----------------------------
        for fault in parsed_result:
            line_range = fault.get("line_range")
            fault_level = fault.get("fault_localization_level")

            if not line_range:
                continue

            # Validate line_range format
            if not isinstance(line_range, (list, tuple)) or len(line_range) != 2:
                print(f"[Chunk {chunk_idx+1}] Skipping fault with invalid line_range format: {line_range}")
                continue

            try:
                start, end = int(line_range[0]), int(line_range[1])
            except (ValueError, TypeError) as e:
                print(f"[Chunk {chunk_idx+1}] Skipping fault with non-numeric line_range: {line_range} - {e}")
                continue

            if valid_start <= start and end <= valid_end:
                extended_range = self._expand_line_range_with_outline(
                    line_range=line_range,
                    outline=outline,
                    fault_level=fault_level,
                )
                print("\n--- Before Line range ---", line_range)

                # Validate extended range before using it
                lines = original_content.splitlines()
                total_lines = len(lines)
                ext_start, ext_end = extended_range

                # Check if extended range is valid, otherwise keep original
                if not (1 <= ext_start <= ext_end <= total_lines):
                    print(f"[WARNING] Extended range {extended_range} is invalid for file with {total_lines} lines. Keeping original range {line_range}.")
                    extended_range = line_range

                fault["line_range"] = extended_range

                snippet = extract_snippet_from_line_range(
                    original_file_content=original_content,
                    line_range=extended_range,
                )

                fault["code_snippet"] = snippet
                # Also set original_snippet for patch generation compatibility
                fault["original_snippet"] = snippet

                fault_locations.append(fault)
                print("\n--- Fault Detected ---")
                print("Code Snippet:\n", snippet)
                print("After Extending, Line Range:", extended_range)
                print("---------------------\n")
            else:
                print(
                    f"[Chunk {chunk_idx+1}] Skipping fault outside chunk range "
                    f"{valid_start}-{valid_end}: {line_range}"
                )

        return fault_locations

    # ------------------------------------------------------------------ #
    # Path & file helpers
    # ------------------------------------------------------------------ #

    def find_full_file_path(self, file_path: str) -> dict:
        """
        Find the best matching full path for a given relative file_path inside repo_path.
        Uses multiple strategies to find the best match even with partial paths.
        """
        # Clean up the input path
        normalized = os.path.normpath(file_path.split(":", 1)[0].strip())
        file_name = os.path.basename(normalized)

        try:
            # Strategy 1: Try direct path from repo root
            abs_path = os.path.join(self.repo_path, normalized)
            if os.path.exists(abs_path) and os.path.isfile(abs_path):
                rel_path = os.path.relpath(abs_path, self.repo_path)
                return {"status": "found", "full_path": abs_path, "relative_path": rel_path}

            # Strategy 2: Search by filename and score by path similarity
            candidates = []
            normalized_parts = normalized.split(os.sep)

            for root, _, files in os.walk(self.repo_path):
                if file_name in files:
                    candidate = os.path.join(root, file_name)
                    rel_candidate = os.path.relpath(candidate, self.repo_path)
                    rel_parts = rel_candidate.split(os.sep)

                    # Score based on:
                    # 1. Suffix match (how many trailing path components match)
                    # 2. Common path elements
                    suffix_score = 0
                    for i in range(1, min(len(normalized_parts), len(rel_parts)) + 1):
                        if normalized_parts[-i] == rel_parts[-i]:
                            suffix_score += 1
                        else:
                            break

                    # Bonus for matching directory structure
                    common_elements = len(set(normalized_parts) & set(rel_parts))

                    # Combined score: prioritize suffix match, then common elements
                    score = (suffix_score * 100) + common_elements

                    candidates.append((score, candidate, rel_candidate))
                    print(f"[Path Match] {rel_candidate} score={score} (suffix={suffix_score}, common={common_elements})")

            if candidates:
                # Sort by score (highest first)
                candidates.sort(key=lambda x: x[0], reverse=True)
                best_match = candidates[0][1]
                best_score = candidates[0][0]

                print(f"[Path Resolution] Best match for '{normalized}' -> '{candidates[0][2]}' (score={best_score})")

                return {
                    "status": "found",
                    "full_path": best_match,
                    "relative_path": candidates[0][2],  # Already calculated relative path
                    "all_candidates": [c[1] for c in candidates],
                    "match_score": best_score
                }

        except Exception as e:
            print(f"[Path Resolution Error] {e}")
            return {"status": "error", "error": str(e)}

        # Strategy 3 (Fallback): For external paths, try last 2 components
        # Example: .venv/.../pytest_asyncio/plugin.py -> search for pytest_asyncio/plugin.py
        parts = normalized.split(os.sep)
        if len(parts) >= 2:
            last_two = os.path.join(parts[-2], parts[-1])
            print(f"[Path Resolution] Trying last 2 components: {last_two}")

            # Search repo tree for files matching this pattern
            for root, _, files in os.walk(self.repo_path):
                if parts[-1] in files:
                    candidate = os.path.join(root, parts[-1])
                    rel_candidate = os.path.relpath(candidate, self.repo_path)

                    # Check if the relative path ends with our pattern
                    if rel_candidate.endswith(last_two):
                        print(f"[Path Resolution] Found via last-2 pattern: {rel_candidate}")
                        return {"status": "found", "full_path": candidate, "relative_path": rel_candidate}

        print(f"[Path Resolution] No match found for '{normalized}'")
        return {"status": "not_found"}

    def _parse_notebook(self, notebook_path: str) -> str:
        """
        Parse Jupyter notebook and extract code cells as readable Python code.
        Returns formatted code with cell markers for reference.
        """
        try:
            with open(notebook_path, "r", encoding="utf-8") as f:
                notebook = json.load(f)

            code_lines = []
            cells = notebook.get("cells", [])

            for idx, cell in enumerate(cells):
                cell_type = cell.get("cell_type", "")

                if cell_type == "code":
                    # Extract source lines
                    source = cell.get("source", [])

                    # Handle both list and string formats
                    if isinstance(source, list):
                        cell_code = "".join(source)
                    else:
                        cell_code = source

                    if cell_code.strip():
                        # Add cell marker for debugging
                        code_lines.append(f"# Cell {idx + 1}")
                        code_lines.append(cell_code.rstrip())
                        code_lines.append("")  # Blank line between cells

            return "\n".join(code_lines)

        except Exception as e:
            print(f"[WARN] Failed to parse notebook {notebook_path}: {e}")
            return ""

    def _read_file_content(self, resolved_path: str) -> str:
        """Return file content as a string, or '' if file is missing/unreadable."""
        self._ensure_repo_at_commit(self.failed_commit, require_clean=True)
        if not os.path.exists(resolved_path):
            print(f"[WARN] File not found: {resolved_path}")
            return ""

        try:
            # Special handling for Jupyter notebooks
            if resolved_path.endswith('.ipynb'):
                print(f"[FL] Parsing notebook: {resolved_path}")
                return self._parse_notebook(resolved_path)

            # Regular file reading
            with open(resolved_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            print(f"[WARN] Could not read {resolved_path}: {e}")
            return ""

    # ------------------------------------------------------------------ #
    # LLM helpers
    # ------------------------------------------------------------------ #

    def _call_llm_directly(self, prompt: str) -> dict:
        token_limit = get_prompt_token_budget(self.model_name)
        chunks = chunk_log_by_tokens(prompt, max_tokens=token_limit, model=self.model_name)

        for chunk in chunks:
            try:
                raw_response = self.llm.invoke([HumanMessage(content=chunk)]).content.strip()
                raw_response = re.sub(
                    r"^```(?:json)?\s*|```$",
                    "",
                    raw_response.strip(),
                    flags=re.DOTALL,
                )
                return self.safe_parse_json(raw_response)
            except Exception as e:
                print(f"[ERROR] LLM call failed while parsing: {e}")
                raise

    def safe_parse_json(self, text: str) -> Dict:
        try:
            return self.parser.parse(text)
        except Exception as e:
            print("[!] Primary parser failed. Attempting cleanup...")
            try:
                cleaned = text.strip().strip("```json").strip("```").strip()
                return json.loads(cleaned)
            except Exception as second_error:
                print("[!] Fallback parsing failed.")
                raise ValueError(f"JSON parsing failed: {e}\n\nRaw:\n{text}")

    # ------------------------------------------------------------------ #
    # Misc helpers
    # ------------------------------------------------------------------ #

    def _numbered_file_content(self, content: str, offset: int = 0) -> str:
        return "\n".join(
            f"{idx+1:04d}: {line}" for idx, line in enumerate(content.splitlines())
        )

    def detect_file_type(self, file_path: str) -> str:
        """Detect programming/config language based on file extension."""
        ext = Path(file_path).suffix.lower()
        mapping = {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".sh": "bash",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".json": "json",
            ".dockerfile": "dockerfile",
            ".rst": "restructuredtext",
            ".md": "markdown",
        }

        if ext == "" and Path(file_path).name.lower() == "dockerfile":
            return "dockerfile"
        return mapping.get(ext, "text")

    def _chunk_file(self, file_content: str) -> List[Dict[str, Any]]:
        # Get model-specific chunk thresholds
        chunk_size, overlap = get_fl_chunk_threshold(self.model_name)
        print(f"[FL Chunking] Using chunk_size={chunk_size}, overlap={overlap} for model={self.model_name}")
        lines = file_content.splitlines()
        total_lines = len(lines)
        chunks: List[Dict[str, Any]] = []

        if total_lines == 0:
            return chunks

        step = max(1, chunk_size - overlap)

        slice_start = 0
        while slice_start < total_lines:
            slice_end = min(slice_start + chunk_size, total_lines)

            # NO-GAP VALID WINDOW:
            # include the leading overlap in the current chunk
            # only trim the trailing overlap (except last chunk)
            valid_start = slice_start  # 0-based inclusive
            valid_end = slice_end if slice_end == total_lines else (slice_end - overlap)

            # defensive
            if valid_end < valid_start:
                valid_start = slice_start
                valid_end = slice_end

            chunk_lines = lines[slice_start:slice_end]

            chunks.append(
                {
                    "content": "\n".join(chunk_lines),
                    "line_range": (slice_start + 1, slice_end),      # absolute 1-based
                    "valid_start": valid_start + 1,                 # absolute 1-based
                    "valid_end": valid_end,                         # absolute 1-based
                }
            )

            slice_start += step

        return chunks


    def _save_fault_localization_error(
        self,
        sha: str,
        error: Exception,
        tool_name: str = "",
        prompt_name: str = "",
        extra_context: Optional[dict] = None,
    ):
        """
        Save detailed fault localization error info to JSON file.
        """
        base_dir = os.path.join(
            self.config["exception_dir"], "interrupted_fault_localization"
        )
        os.makedirs(base_dir, exist_ok=True)

        fname = f"{self.failed_commit}.json"
        filepath = os.path.join(base_dir, fname)

        error_info = {
            "sha_fail": sha or self.failed_commit,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "tool": tool_name,
            "prompt_name": prompt_name,
            "Agent": "FaultLocalization",
        }

        if extra_context:
            error_info["context"] = extra_context

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(error_info, f, indent=4)

        return error_info

    def _expand_line_range_with_outline(
    self,
    line_range: List[int],
    outline: List[dict],
    fault_level: Optional[str] = None,
    ) -> List[int]:
        """
        Expand/normalize [start, end] using the outline.

        Contract by fault_level:
        - "method": return the entire containing function/method (tightest).
        - "import_block": return the containing import block (tightest).
        - "line": if inside decorator_block -> return that block; else return +/-5 lines.
        - "class": return the dedicated class per rules (as before).
        - anything else / None: return tightest containing node of any kind.
        """

        if not line_range:
            return line_range

        # Validate line_range format
        if not isinstance(line_range, (list, tuple)) or len(line_range) != 2:
            print(f"[WARN] Invalid line_range format in _expand_line_range_with_outline: {line_range}")
            return line_range

        try:
            start, end = int(line_range[0]), int(line_range[1])
        except (ValueError, TypeError) as e:
            print(f"[WARN] Non-numeric line_range in _expand_line_range_with_outline: {line_range} - {e}")
            return line_range

        # Normalize ordering defensively
        if end < start:
            start, end = end, start

        # ------------------------------------------------------------------
        # LINE LEVEL:
        # 1) If (start,end) is inside a decorator_block, return decorator_block span
        # 2) Otherwise, return +/-5 lines around the original range
        # ------------------------------------------------------------------
        if fault_level == "line":
            if outline:
                # flatten outline (no side effects)
                flat_nodes: List[dict] = []

                def _visit(node: dict):
                    if not isinstance(node, dict):
                        return
                    flat_nodes.append(node)
                    for ch in (node.get("children") or []):
                        _visit(ch)

                for node in outline:
                    _visit(node)

                def _contains(node: dict, s: int, e: int) -> bool:
                    a, b = node.get("start"), node.get("end")
                    return isinstance(a, int) and isinstance(b, int) and a <= s and e <= b

                dec_blocks = [
                    n for n in flat_nodes
                    if n.get("kind") == "decorator_block" and _contains(n, start, end)
                ]

                if dec_blocks:
                    # tightest decorator block (smallest span, then earliest start)
                    chosen = min(
                        dec_blocks,
                        key=lambda n: (int(n["end"]) - int(n["start"]), int(n["start"]))
                    )
                    expanded = [int(chosen["start"]), int(chosen["end"])]
                    # ensure it still contains original range
                    return expanded if expanded[0] <= start and end <= expanded[1] else [start, end]

            # fallback: +/- 5 lines
            s = max(1, start - 5)
            e = end + 5
            return [s, e] if s <= start and end <= e else [start, end]

        # If outline missing/unusable, we can't expand to method/class/import boundaries
        if not outline:
            return [start, end]

        # Flatten with parent pointers (without mutating the original outline dicts).
        flat: List[dict] = []

        def visit(node: dict, parent: Optional[dict] = None):
            if not isinstance(node, dict):
                return
            n = dict(node)  # copy to avoid side effects
            n["_parent"] = parent
            children = node.get("children") or []
            n["children"] = children
            flat.append(n)
            for child in children:
                visit(child, n)

        for node in outline:
            visit(node, None)

        def contains(node: dict, s: int, e: int) -> bool:
            a, b = node.get("start"), node.get("end")
            return isinstance(a, int) and isinstance(b, int) and a <= s and e <= b

        candidates = [n for n in flat if contains(n, start, end)]
        if not candidates:
            return [start, end]

        def tightest(nodes: List[dict]) -> dict:
            return min(nodes, key=lambda n: (int(n["end"]) - int(n["start"]), int(n["start"])))

        # ---------------------------
        # METHOD LEVEL: tightest containing function/method
        # ---------------------------
        if fault_level == "method":
            funcs = [c for c in candidates if c.get("kind") in {"func", "method"}]
            if funcs:
                chosen = tightest(funcs)
                expanded = [int(chosen["start"]), int(chosen["end"])]
                return expanded if expanded[0] <= start and end <= expanded[1] else [start, end]
            return [start, end]

        # ---------------------------
        # IMPORT BLOCK LEVEL: tightest containing import block
        # ---------------------------
        if fault_level == "import_block":
            imps = [c for c in candidates if c.get("kind") == "import_block"]
            if imps:
                chosen = tightest(imps)
                expanded = [int(chosen["start"]), int(chosen["end"])]
                return expanded if expanded[0] <= start and end <= expanded[1] else [start, end]
            return [start, end]

        # ---------------------------
        # CLASS LEVEL: dedicated class per rules (your existing logic)
        # ---------------------------
        if fault_level == "class":
            class_candidates = [c for c in candidates if c.get("kind") == "class"]
            if not class_candidates:
                return [start, end]

            owning = tightest(class_candidates)
            cls_start, cls_end = int(owning["start"]), int(owning["end"])

            parent = owning.get("_parent")
            if parent and parent.get("kind") == "class":
                expanded = [cls_start, cls_end]
                return expanded if expanded[0] <= start and end <= expanded[1] else [start, end]

            direct_nested = [
                ch for ch in (owning.get("children") or [])
                if isinstance(ch, dict)
                and ch.get("kind") == "class"
                and isinstance(ch.get("start"), int)
                and isinstance(ch.get("end"), int)
            ]
            direct_nested.sort(key=lambda n: int(n["start"]))

            if not direct_nested:
                expanded = [cls_start, cls_end]
                return expanded if expanded[0] <= start and end <= expanded[1] else [start, end]

            first_child_start = int(direct_nested[0]["start"])
            header_end = first_child_start - 1

            if cls_start <= start and end <= header_end:
                expanded = [cls_start, header_end]
                return expanded if expanded[0] <= start and end <= expanded[1] else [start, end]

            return [start, end]

        # ---------------------------
        # DEFAULT: tightest containing node of any kind
        # ---------------------------
        chosen = tightest(candidates)
        expanded = [int(chosen["start"]), int(chosen["end"])]
        return expanded if expanded[0] <= start and end <= expanded[1] else [start, end]
