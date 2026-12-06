#!/usr/bin/env python3
"""
Generate failure type success table for the paper.

This script:
1. Loads the dataset with annotator_3_failure_types
2. For each model (Agent/Retrieval), counts:
   - Total occurrences of each failure type
   - Successful repairs for each failure type
3. Outputs in LaTeX table format matching the paper structure
"""

import json
import pandas as pd
from collections import defaultdict
from pathlib import Path


def load_dataset_with_labels(dataset_path):
    """Load dataset with annotator 3 final labels."""
    df = pd.read_parquet(dataset_path)
    print(f"✓ Loaded dataset: {len(df)} instances")
    return df


def load_model_results(results_path):
    """Load model results JSONL file."""
    results = {}

    if not Path(results_path).exists():
        print(f"⚠️  Results not found: {results_path}")
        return results

    with open(results_path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                instance_id = str(data.get('id'))
                conclusion = data.get('conclusion', '')
                results[instance_id] = (conclusion == 'success')

    return results


def count_failure_type_occurrences(df):
    """Count total occurrences of each failure type."""
    failure_counts = defaultdict(int)

    for idx, row in df.iterrows():
        failure_types_str = row.get('annotator_3_failure_types', '')

        if pd.isna(failure_types_str) or not failure_types_str:
            continue

        # Split by comma
        failure_types = [ft.strip() for ft in str(failure_types_str).split(',')]

        for ft in failure_types:
            if ft:
                failure_counts[ft] += 1

    return dict(failure_counts)


def analyze_model_results(df, model_results, failure_type_order):
    """Analyze success count per failure type for a model."""
    success_counts = {ft: 0 for ft in failure_type_order}

    for idx, row in df.iterrows():
        instance_id = str(row['id'])

        # Check if this instance was successful
        is_success = model_results.get(instance_id, False)

        if not is_success:
            continue

        # Get failure types
        failure_types_str = row.get('annotator_3_failure_types', '')

        if pd.isna(failure_types_str) or not failure_types_str:
            continue

        # Split by comma
        failure_types = [ft.strip() for ft in str(failure_types_str).split(',')]

        # Count success for each failure type
        for ft in failure_types:
            if ft and ft in success_counts:
                success_counts[ft] += 1

    return success_counts


def generate_table(df, model_configs):
    """Generate the complete table data."""

    # 1. Count total occurrences of each failure type
    print("\n" + "=" * 80)
    print("COUNTING FAILURE TYPE OCCURRENCES")
    print("=" * 80)

    total_occurrences = count_failure_type_occurrences(df)

    # Sort by occurrence (descending)
    sorted_failure_types = sorted(total_occurrences.items(), key=lambda x: x[1], reverse=True)

    print(f"\nTotal failure types: {len(sorted_failure_types)}")
    for ft, count in sorted_failure_types:
        print(f"  {ft:<30} : {count:>3}")

    # 2. Analyze each model
    print("\n" + "=" * 80)
    print("ANALYZING MODEL RESULTS")
    print("=" * 80)

    # Failure type order for table
    failure_type_order = [ft for ft, _ in sorted_failure_types]

    # Store results
    table_data = []

    for ft in failure_type_order:
        row = {
            'failure_type': ft,
            'occurrence': total_occurrences[ft]
        }

        # Analyze each model
        for model_name, model_info in model_configs.items():
            agent_results = load_model_results(model_info['agent'])
            retrieval_results = load_model_results(model_info['retrieval'])

            agent_success = analyze_model_results(df, agent_results, failure_type_order)
            retrieval_success = analyze_model_results(df, retrieval_results, failure_type_order)

            row[f'{model_name}_agent'] = agent_success[ft]
            row[f'{model_name}_retrieval'] = retrieval_success[ft]

        table_data.append(row)

    return pd.DataFrame(table_data)


def print_latex_table(table_df, model_names):
    """Print LaTeX table format."""

    print("\n" + "=" * 80)
    print("LATEX TABLE OUTPUT")
    print("=" * 80)
    print()

    # Header
    print("\\begin{tabular}{l c " + "cc " * len(model_names) + "}")
    print("\\toprule")

    # Column headers
    header1 = "\\multirow{2}{*}{\\textbf{CI Failure Type}} &\n"
    header1 += "\\multirow{2}{*}{\\textbf{\\#Occur.}} &\n"

    for i, model in enumerate(model_names):
        header1 += f"\\multicolumn{{2}}{{c}}{{\\textbf{{{model}}}}}"
        if i < len(model_names) - 1:
            header1 += " &\n"
        else:
            header1 += " \\\\"

    print(header1)

    # Cmidrule for each model
    cmidrule = ""
    for i, _ in enumerate(model_names):
        col_start = 3 + i * 2
        col_end = col_start + 1
        cmidrule += f"\\cmidrule(lr){{{col_start}-{col_end}}}"
    print(cmidrule)

    # Agent/Retrieval headers
    header2 = "& &"
    for i, _ in enumerate(model_names):
        header2 += " \\textbf{Agent} & \\textbf{Retrieval}"
        if i < len(model_names) - 1:
            header2 += " &"
        else:
            header2 += " \\\\"

    print(header2)
    print("\\midrule")

    # Data rows
    total_occ = 0
    total_success = {model: {'agent': 0, 'retrieval': 0} for model in model_names}

    for idx, row in table_df.iterrows():
        ft = row['failure_type']
        occ = row['occurrence']
        total_occ += occ

        # Format failure type name for LaTeX
        ft_latex = ft.replace('_', '\\_')

        line = f"{ft_latex:<20} & {occ:>3} &"

        for model_key, model_name in zip(['gpt5', 'deepseek_coder', 'deepseek_chat', 'gpt4o'], model_names):
            agent_val = row[f'{model_key}_agent']
            retrieval_val = row[f'{model_key}_retrieval']

            total_success[model_name]['agent'] += agent_val
            total_success[model_name]['retrieval'] += retrieval_val

            line += f" {agent_val:>2} & {retrieval_val:>2}"
            if model_key != 'gpt4o':
                line += " &"

        line += " \\\\"
        print(line)

    # Total row
    print("\\midrule")
    total_line = f"\\textbf{{Total}} & \\textbf{{{total_occ}}} &"

    for model_name in model_names:
        agent_total = total_success[model_name]['agent']
        retrieval_total = total_success[model_name]['retrieval']

        total_line += f" {agent_total} & {retrieval_total}"
        if model_name != model_names[-1]:
            total_line += " &"

    total_line += " \\\\"
    print(total_line)

    print("\\bottomrule")
    print("\\end{tabular}")


def print_summary_stats(table_df, model_names):
    """Print summary statistics."""

    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)

    total_occurrences = table_df['occurrence'].sum()
    print(f"\nTotal failure type occurrences: {total_occurrences}")
    print(f"Unique failure types: {len(table_df)}")

    print("\n" + "-" * 80)
    print("MODEL SUCCESS COUNTS")
    print("-" * 80)

    for model_key, model_name in zip(['gpt5', 'deepseek_coder', 'deepseek_chat', 'gpt4o'], model_names):
        agent_total = table_df[f'{model_key}_agent'].sum()
        retrieval_total = table_df[f'{model_key}_retrieval'].sum()

        print(f"\n{model_name}:")
        print(f"  Agent:     {agent_total:>3} / {total_occurrences} ({100*agent_total/total_occurrences:.1f}%)")
        print(f"  Retrieval: {retrieval_total:>3} / {total_occurrences} ({100*retrieval_total/total_occurrences:.1f}%)")


def main():
    print("=" * 80)
    print("GENERATING FAILURE TYPE SUCCESS TABLE")
    print("=" * 80)

    # Paths
    dataset_path = "dataset/lca_dataset_with_final_labels.parquet"

    # Model configurations
    model_configs = {
        'gpt5': {
            'agent': 'baselines/results/gpt-5-mini_llm/jobs_results_diff.jsonl',
            'retrieval': 'baselines/results/gpt-5-mini_bm25/jobs_results_diff.jsonl'
        },
        'deepseek_coder': {
            'agent': 'baselines/results/deepseek-coder_llm/jobs_results_diff.jsonl',
            'retrieval': 'baselines/results/deepseek-coder_bm25/jobs_results_diff.jsonl'
        },
        'deepseek_chat': {
            'agent': 'baselines/results/deepseek-chat_llm/jobs_results_diff.jsonl',
            'retrieval': 'baselines/results/deepseek-chat_bm25/jobs_results_diff.jsonl'
        },
        'gpt4o': {
            'agent': 'baselines/results/gpt-4o-mini_llm/jobs_results_diff.jsonl',
            'retrieval': 'baselines/results/gpt-4o-mini_bm25/jobs_results_diff.jsonl'
        }
    }

    model_names = ['GPT-5-mini', 'DeepSeek-Coder', 'DeepSeek-Chat', 'GPT-4o-mini']

    # Load dataset
    df = load_dataset_with_labels(dataset_path)

    # Generate table
    table_df = generate_table(df, model_configs)

    # Save to CSV
    output_csv = "analysis/failure_type_success_table.csv"
    table_df.to_csv(output_csv, index=False)
    print(f"\n✓ Saved table data to: {output_csv}")

    # Print LaTeX table
    print_latex_table(table_df, model_names)

    # Print summary
    print_summary_stats(table_df, model_names)

    print("\n" + "=" * 80)
    print("✅ TABLE GENERATION COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
