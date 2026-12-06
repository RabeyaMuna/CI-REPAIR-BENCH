#!/usr/bin/env python3
"""
Analyze which CI failure types were successfully vs unsuccessfully repaired.

UPDATED: Now uses annotator_3_failure_types from the dataset (final validated labels).

ALGORITHM:
1. Load dataset with annotator_3_failure_types (from dataset/lca_dataset_with_final_labels.parquet)
2. Load repair results (from baselines/results/{model}/jobs_results_diff.jsonl)
3. For each failure type:
   - Count total instances with that failure type
   - Count successful repairs (conclusion == 'success')
   - Count unsuccessful repairs (conclusion != 'success')
   - Calculate success rate
4. Sort by success rate to identify which failure types are hardest to fix
5. Output statistics and save detailed results
6. Generate comparison across multiple models

This helps identify:
- Which types of CI failures the model struggles with most
- Patterns in unsuccessful repairs
- Areas for model improvement
- Comparison across different models and strategies (LLM vs BM25)
"""

import json
import os
import pandas as pd
from collections import defaultdict


def load_jsonl(filepath):
    """Load JSONL file into list of dictionaries."""
    data = []
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
    return data


def load_dataset_with_labels(dataset_path):
    """
    Load dataset with annotator_3_failure_types (final validated labels).

    Returns: DataFrame with id and annotator_3_failure_types columns
    """
    df = pd.read_parquet(dataset_path)
    print(f"✓ Loaded dataset: {len(df)} instances")

    # Check for labels
    labeled = df['annotator_3_failure_types'].notna().sum()
    print(f"✓ Instances with labels: {labeled}/{len(df)} ({100*labeled/len(df):.1f}%)")

    return df


def extract_failure_types_from_dataset(df):
    """
    Extract failure types from dataset.

    Returns: dict mapping instance_id -> list of failure types
    """
    id_to_failures = {}

    for idx, row in df.iterrows():
        instance_id = str(row['id'])
        failure_types_str = row.get('annotator_3_failure_types', '')

        if pd.isna(failure_types_str) or not failure_types_str:
            continue

        # Split by comma
        failure_types = [ft.strip() for ft in str(failure_types_str).split(',')]

        if failure_types:
            id_to_failures[instance_id] = failure_types

    return id_to_failures


def analyze_failure_type_success(results_file, df):
    """
    Analyze success rates by original failure type.

    Args:
        results_file: Path to jobs_results_diff.jsonl
        df: DataFrame with annotator_3_failure_types

    Returns: dict of failure_type -> {total, successful, unsuccessful, success_rate, ...}
    """

    # Load job results
    all_jobs = load_jsonl(results_file)
    print(f"Loaded {len(all_jobs)} job results")

    # Extract failure types from dataset
    id_to_failures = extract_failure_types_from_dataset(df)
    print(f"Loaded failure types for {len(id_to_failures)} instances")

    # Initialize stats tracking
    failure_type_stats = defaultdict(lambda: {
        'total': 0,
        'successful': 0,
        'unsuccessful': 0,
        'success_rate': 0.0,
        'successful_ids': [],
        'unsuccessful_ids': []
    })

    # Track instances not found in classifications
    missing_classifications = []

    # Analyze each job
    for job in all_jobs:
        job_id = str(job.get('id', ''))
        conclusion = job.get('conclusion', '')

        # Get failure types for this instance
        failure_types = id_to_failures.get(job_id, [])

        if not failure_types:
            missing_classifications.append(job_id)
            failure_types = ['Unknown']

        # Update stats for each failure type
        # (instances can have multiple failure types)
        for ft in failure_types:
            failure_type_stats[ft]['total'] += 1

            if conclusion == 'success':
                failure_type_stats[ft]['successful'] += 1
                failure_type_stats[ft]['successful_ids'].append(job_id)
            else:
                failure_type_stats[ft]['unsuccessful'] += 1
                failure_type_stats[ft]['unsuccessful_ids'].append(job_id)

    # Calculate success rates
    for ft, stats in failure_type_stats.items():
        if stats['total'] > 0:
            stats['success_rate'] = (stats['successful'] / stats['total']) * 100

    if missing_classifications:
        print(f"\nWARNING: {len(missing_classifications)} instances missing classifications")
        print(f"  Sample IDs: {missing_classifications[:5]}")

    return dict(failure_type_stats)


def print_results(stats):
    """Print formatted results table."""

    # Sort by success rate (ascending) to show hardest failure types first
    sorted_stats = sorted(stats.items(), key=lambda x: x[1]['success_rate'])

    print("\nFAILURE TYPE SUCCESS RATES (sorted by difficulty):")
    print("=" * 90)
    print(f"{'Failure Type':<40} {'Total':>6} {'Success':>7} {'Failed':>7} {'Success Rate':>12}")
    print("-" * 90)

    for ft, data in sorted_stats:
        print(f"{ft:<40} {data['total']:>6} {data['successful']:>7} "
              f"{data['unsuccessful']:>7} {data['success_rate']:>11.1f}%")

    # Overall statistics (note: sum may be > total due to multiple failure types per instance)
    total_instances = sum(data['total'] for data in stats.values())
    total_successful = sum(data['successful'] for data in stats.values())
    overall_success_rate = (total_successful / total_instances * 100) if total_instances > 0 else 0

    print("-" * 90)
    print(f"{'TOTAL (with overlap)':<40} {total_instances:>6} {total_successful:>7} "
          f"{total_instances - total_successful:>7} {overall_success_rate:>11.1f}%")


def identify_hardest_types(stats, threshold=20, min_instances=5):
    """Identify failure types that are hardest to fix."""
    hardest_types = [
        (ft, data) for ft, data in stats.items()
        if data['success_rate'] < threshold and data['total'] >= min_instances
    ]

    if hardest_types:
        print(f"\nHARDEST FAILURE TYPES (Success Rate < {threshold}%, n >= {min_instances}):")
        print("-" * 90)
        for ft, data in sorted(hardest_types, key=lambda x: x[1]['success_rate']):
            print(f"  {ft:<40} {data['success_rate']:>5.1f}% ({data['successful']}/{data['total']})")

    return hardest_types


def save_results(stats, output_file):
    """Save detailed results to JSON file."""

    # Convert to serializable format (limit ID lists to save space)
    output_data = {
        ft: {
            'total': data['total'],
            'successful': data['successful'],
            'unsuccessful': data['unsuccessful'],
            'success_rate': data['success_rate'],
            'successful_ids_sample': data['successful_ids'][:20],
            'unsuccessful_ids_sample': data['unsuccessful_ids'][:20]
        }
        for ft, data in stats.items()
    }

    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\nDetailed analysis saved to: {output_file}")


def analyze_all_models(df, model_configs):
    """Analyze all models and generate comparison."""

    all_model_stats = {}

    print("\n" + "=" * 90)
    print("ANALYZING ALL MODELS")
    print("=" * 90)

    for model_name, results_file in model_configs.items():
        if not os.path.exists(results_file):
            print(f"\n⚠️  Skipping {model_name}: Results file not found")
            continue

        print(f"\n{'=' * 90}")
        print(f"MODEL: {model_name}")
        print('=' * 90)

        stats = analyze_failure_type_success(results_file, df)
        all_model_stats[model_name] = stats

        # Print results for this model
        print_results(stats)

        # Identify hardest types
        identify_hardest_types(stats, threshold=20, min_instances=5)

        # Save detailed results
        output_file = results_file.replace('jobs_results_diff.jsonl', 'failure_type_success_analysis.json')
        save_results(stats, output_file)

    return all_model_stats


def print_comparison_table(all_model_stats):
    """Print comparison table across all models."""

    print("\n" + "=" * 120)
    print("COMPARISON TABLE: SUCCESS RATES BY FAILURE TYPE ACROSS MODELS")
    print("=" * 120)

    # Get all failure types
    all_failure_types = set()
    for stats in all_model_stats.values():
        all_failure_types.update(stats.keys())

    # Sort by average occurrence
    failure_type_avg = {}
    for ft in all_failure_types:
        avg = sum(stats.get(ft, {}).get('total', 0) for stats in all_model_stats.values()) / len(all_model_stats)
        failure_type_avg[ft] = avg

    sorted_failure_types = sorted(failure_type_avg.items(), key=lambda x: x[1], reverse=True)

    # Print header
    model_names = list(all_model_stats.keys())
    header = f"{'Failure Type':<35}"
    for model in model_names:
        # Truncate model name if too long
        model_short = model[:18]
        header += f" {model_short:>18}"
    print(header)
    print("-" * 120)

    # Print data
    for ft, _ in sorted_failure_types:
        row = f"{ft:<35}"
        for model in model_names:
            stats = all_model_stats[model].get(ft, {})
            success = stats.get('successful', 0)
            total = stats.get('total', 0)
            rate = stats.get('success_rate', 0.0)
            if total > 0:
                row += f" {success:>3}/{total:<3} ({rate:>5.1f}%)"
            else:
                row += f" {'-':>18}"
        print(row)

    # Print totals
    print("-" * 120)
    total_row = f"{'TOTAL':<35}"
    for model in model_names:
        stats = all_model_stats[model]
        total_success = sum(s['successful'] for s in stats.values())
        total_occ = sum(s['total'] for s in stats.values())
        total_rate = (total_success / total_occ * 100) if total_occ > 0 else 0
        total_row += f" {total_success:>3}/{total_occ:<3} ({total_rate:>5.1f}%)"
    print(total_row)


def main():
    print("=" * 90)
    print("ANALYZING REPAIR SUCCESS RATES BY FAILURE TYPE (ALL MODELS)")
    print("=" * 90)
    print()

    # Dataset path
    dataset_path = "dataset/lca_dataset_with_final_labels.parquet"

    # Verify dataset exists
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset not found: {dataset_path}")
        return

    # Load dataset
    df = load_dataset_with_labels(dataset_path)

    # Model configurations (all available results)
    model_configs = {
        'GPT-5-mini (LLM)': 'baselines/results/gpt-5-mini_llm/jobs_results_diff.jsonl',
        'GPT-5-mini (BM25)': 'baselines/results/gpt-5-mini_bm25/jobs_results_diff.jsonl',
        'GPT-4o-mini (LLM)': 'baselines/results/gpt-4o-mini_llm/jobs_results_diff.jsonl',
        'GPT-4o-mini (BM25)': 'baselines/results/gpt-4o-mini_bm25/jobs_results_diff.jsonl',
        'DeepSeek-Coder (LLM)': 'baselines/results/deepseek-coder_llm/jobs_results_diff.jsonl',
        'DeepSeek-Coder (BM25)': 'baselines/results/deepseek-coder_bm25/jobs_results_diff.jsonl',
        'DeepSeek-Chat (LLM)': 'baselines/results/deepseek-chat_llm/jobs_results_diff.jsonl',
        'DeepSeek-Chat (BM25)': 'baselines/results/deepseek-chat_bm25/jobs_results_diff.jsonl',
        'DeepSeek-V4-Flash (LLM)': 'baselines/results/deepseek-v4-flash_llm/jobs_results_diff.jsonl',
    }

    # Analyze all models
    all_model_stats = analyze_all_models(df, model_configs)

    # Print comparison table
    if len(all_model_stats) > 1:
        print_comparison_table(all_model_stats)

    # Save combined summary
    summary_file = "analysis/all_models_failure_type_comparison.json"
    with open(summary_file, 'w') as f:
        json.dump({
            model: {
                ft: {
                    'total': stats['total'],
                    'successful': stats['successful'],
                    'unsuccessful': stats['unsuccessful'],
                    'success_rate': stats['success_rate']
                }
                for ft, stats in model_stats.items()
            }
            for model, model_stats in all_model_stats.items()
        }, f, indent=2)

    print(f"\n✓ Combined comparison saved to: {summary_file}")

    print("\n" + "=" * 90)
    print("ANALYSIS COMPLETE")
    print("=" * 90)
    print("""
This analysis:
1. Loaded dataset with annotator_3_failure_types (final validated labels)
2. Loaded repair results from all available models
3. For each failure type:
   - Counted total instances
   - Counted successful vs unsuccessful repairs
   - Calculated success rate
4. Sorted results by success rate to identify hardest types
5. Generated comparison across all models

Key findings can help identify:
- Which CI failure types are hardest for models to fix
- Which models perform best on which failure types
- Potential areas for model improvement
- Patterns in unsuccessful repairs
    """)


if __name__ == "__main__":
    main()
