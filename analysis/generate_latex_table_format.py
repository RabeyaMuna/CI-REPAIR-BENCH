#!/usr/bin/env python3
"""
Generate LaTeX table in the EXACT format needed for the paper.

Format matches the pasted table structure with:
- Failure types sorted by occurrence
- Agent (LLM) and Retrieval (BM25) columns for each model
- Success counts (not rates)
"""

import json
import pandas as pd
from collections import defaultdict


def load_all_model_comparison():
    """Load data from individual model analysis files."""

    model_files = {
        'GPT-5-mini (LLM)': 'baselines/results/gpt-5-mini_llm/failure_type_success_analysis.json',
        'GPT-5-mini (BM25)': 'baselines/results/gpt-5-mini_bm25/failure_type_success_analysis.json',
        'GPT-4o-mini (LLM)': 'baselines/results/gpt-4o-mini_llm/failure_type_success_analysis.json',
        'GPT-4o-mini (BM25)': 'baselines/results/gpt-4o-mini_bm25/failure_type_success_analysis.json',
        'DeepSeek-Coder (LLM)': 'baselines/results/deepseek-coder_llm/failure_type_success_analysis.json',
        'DeepSeek-Coder (BM25)': 'baselines/results/deepseek-coder_bm25/failure_type_success_analysis.json',
        'DeepSeek-Chat (LLM)': 'baselines/results/deepseek-chat_llm/failure_type_success_analysis.json',
        'DeepSeek-Chat (BM25)': 'baselines/results/deepseek-chat_bm25/failure_type_success_analysis.json',
    }

    all_data = {}

    for model_name, file_path in model_files.items():
        try:
            with open(file_path, 'r') as f:
                all_data[model_name] = json.load(f)
        except FileNotFoundError:
            print(f"⚠️  Warning: {file_path} not found, skipping {model_name}")
            continue

    return all_data


def map_failure_types_to_paper_names(ft):
    """Map internal failure type names to paper-friendly names."""
    mapping = {
        'Linting': 'Code Linting',
        'Code Formatting': 'Code Formatting',
        'Test Failure': 'Test Failure',
        'Runtime Error': 'Runtime Error',
        'Syntax Error': 'Syntax Error',
        'Package Install Error': 'Pkg. Install Error',
        'Configuration Error': 'Configuration Error',
        'Environment Error': 'Environment Error',
        'Assertion Error': 'Assertion Error',
        'Doc/Docstring': 'Doc/Docstring',
        'Type Checking': 'Type Checking',
        'Dependency Issues': 'Dependency Issues',
    }
    return mapping.get(ft, ft)


def generate_latex_table():
    """Generate LaTeX table in exact paper format."""

    # Load data
    data = load_all_model_comparison()

    # Model configurations
    models = {
        'GPT-5-mini': {
            'agent': 'GPT-5-mini (LLM)',
            'retrieval': None  # Will provide later
        },
        'DeepSeek-Coder': {
            'agent': 'DeepSeek-Coder (LLM)',
            'retrieval': 'DeepSeek-Coder (BM25)'
        },
        'DeepSeek-Chat': {
            'agent': 'DeepSeek-Chat (LLM)',
            'retrieval': 'DeepSeek-Chat (BM25)'
        },
        'GPT-4o-mini': {
            'agent': 'GPT-4o-mini (LLM)',
            'retrieval': 'GPT-4o-mini (BM25)'
        }
    }

    # Collect all failure types and their occurrences
    failure_type_data = defaultdict(lambda: {
        'occurrence': 0,
        'GPT-5-mini_agent': 0,
        'GPT-5-mini_retrieval': 0,
        'DeepSeek-Coder_agent': 0,
        'DeepSeek-Coder_retrieval': 0,
        'DeepSeek-Chat_agent': 0,
        'DeepSeek-Chat_retrieval': 0,
        'GPT-4o-mini_agent': 0,
        'GPT-4o-mini_retrieval': 0
    })

    # Extract data from JSON
    for model_name, model_data in data.items():
        # Determine which column this goes in
        if 'GPT-5-mini (LLM)' in model_name:
            col_prefix = 'GPT-5-mini_agent'
        elif 'GPT-5-mini (BM25)' in model_name:
            col_prefix = 'GPT-5-mini_retrieval'
        elif 'GPT-4o-mini (LLM)' in model_name:
            col_prefix = 'GPT-4o-mini_agent'
        elif 'GPT-4o-mini (BM25)' in model_name:
            col_prefix = 'GPT-4o-mini_retrieval'
        elif 'DeepSeek-Coder (LLM)' in model_name:
            col_prefix = 'DeepSeek-Coder_agent'
        elif 'DeepSeek-Coder (BM25)' in model_name:
            col_prefix = 'DeepSeek-Coder_retrieval'
        elif 'DeepSeek-Chat (LLM)' in model_name:
            col_prefix = 'DeepSeek-Chat_agent'
        elif 'DeepSeek-Chat (BM25)' in model_name:
            col_prefix = 'DeepSeek-Chat_retrieval'
        else:
            continue

        for ft, stats in model_data.items():
            # Map to paper name
            paper_ft = map_failure_types_to_paper_names(ft)

            # Update occurrence (use max across models)
            failure_type_data[paper_ft]['occurrence'] = max(
                failure_type_data[paper_ft]['occurrence'],
                stats['total']
            )

            # Update success count
            failure_type_data[paper_ft][col_prefix] = stats['successful']

    # Sort by occurrence (descending)
    sorted_failure_types = sorted(
        failure_type_data.items(),
        key=lambda x: x[1]['occurrence'],
        reverse=True
    )

    # Generate LaTeX
    print("\\begin{table}[H]")
    print("\\caption{")
    print("Results of the reference CI repair framework on \\benchmark.")
    print("\\#Occur.\\ denotes the number of failure-type occurrences (one instance may contribute multiple labels).")
    print("\\textbf{Agent} and \\textbf{Retrieval} denote two CI log analysis strategies.")
    print("}")
    print("\\label{tab:ci_failure_by_model_two_strategies}")
    print("\\centering")
    print("\\footnotesize")
    print("\\setlength{\\tabcolsep}{3.5pt}")
    print("\\renewcommand{\\arraystretch}{1.1}")
    print("\\resizebox{\\textwidth}{!}{%")
    print("\\begin{tabular}{l c cc cc cc cc}")
    print("\\toprule")

    # Header row 1
    print("\\multirow{2}{*}{\\textbf{CI Failure Type}} &")
    print("\\multirow{2}{*}{\\textbf{\\#Occur.}} &")
    print("\\multicolumn{2}{c}{\\textbf{GPT-5-mini}} &")
    print("\\multicolumn{2}{c}{\\textbf{DeepSeek-Coder}} &")
    print("\\multicolumn{2}{c}{\\textbf{DeepSeek-Chat}} &")
    print("\\multicolumn{2}{c}{\\textbf{GPT-4o-mini}} \\\\")

    # Cmidrule
    print("\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}")

    # Header row 2
    print("& & \\textbf{Agent} & \\textbf{Retrieval}")
    print("  & \\textbf{Agent} & \\textbf{Retrieval}")
    print("  & \\textbf{Agent} & \\textbf{Retrieval}")
    print("  & \\textbf{Agent} & \\textbf{Retrieval} \\\\")

    print("\\midrule")
    print("\\multicolumn{10}{c}{\\textbf{(a) Failure-type-level CI Repair}} \\\\")
    print("\\midrule")

    # Data rows
    total_occ = 0
    totals = {
        'GPT-5-mini_agent': 0,
        'GPT-5-mini_retrieval': 0,
        'DeepSeek-Coder_agent': 0,
        'DeepSeek-Coder_retrieval': 0,
        'DeepSeek-Chat_agent': 0,
        'DeepSeek-Chat_retrieval': 0,
        'GPT-4o-mini_agent': 0,
        'GPT-4o-mini_retrieval': 0
    }

    for ft, data_row in sorted_failure_types:
        occ = data_row['occurrence']
        total_occ += occ

        # Format: Failure Type & Occ & A & R & A & R & A & R & A & R \\
        line = f"{ft:<20} & {occ:>3}"

        # Add success counts for each model
        for model in ['GPT-5-mini', 'DeepSeek-Coder', 'DeepSeek-Chat', 'GPT-4o-mini']:
            agent_key = f"{model}_agent"
            retrieval_key = f"{model}_retrieval"

            agent_val = data_row[agent_key]
            retrieval_val = data_row[retrieval_key]

            totals[agent_key] += agent_val
            totals[retrieval_key] += retrieval_val

            line += f" & {agent_val:>2} & {retrieval_val:>2}"

        line += " \\\\"
        print(line)

    # Total row
    print("\\midrule")
    total_line = f"\\textbf{{Total}} & \\textbf{{{total_occ}}}"

    for model in ['GPT-5-mini', 'DeepSeek-Coder', 'DeepSeek-Chat', 'GPT-4o-mini']:
        agent_key = f"{model}_agent"
        retrieval_key = f"{model}_retrieval"

        total_line += f" & {totals[agent_key]} & {totals[retrieval_key]}"

    total_line += " \\\\"
    print(total_line)

    print("\\bottomrule")
    print("\\end{tabular}%")
    print("}")
    print("\\end{table}")

    # Also print plain text version
    print("\n" + "=" * 120)
    print("PLAIN TEXT VERSION")
    print("=" * 120)
    print(f"\n{'Failure Type':<25} {'#Occ':>6} | GPT-5-mini  | DeepSeek-C  | DeepSeek-Ch | GPT-4o-mini")
    print(f"{'':25} {'':>6} | Agt  Ret   | Agt  Ret   | Agt  Ret   | Agt  Ret")
    print("-" * 120)

    for ft, data_row in sorted_failure_types:
        occ = data_row['occurrence']

        line = f"{ft:<25} {occ:>6} |"

        for model in ['GPT-5-mini', 'DeepSeek-Coder', 'DeepSeek-Chat', 'GPT-4o-mini']:
            agent_val = data_row[f"{model}_agent"]
            retrieval_val = data_row[f"{model}_retrieval"]
            line += f" {agent_val:>3}  {retrieval_val:>3}  |"

        print(line)

    print("-" * 120)
    total_line = f"{'TOTAL':<25} {total_occ:>6} |"
    for model in ['GPT-5-mini', 'DeepSeek-Coder', 'DeepSeek-Chat', 'GPT-4o-mini']:
        agent_val = totals[f"{model}_agent"]
        retrieval_val = totals[f"{model}_retrieval"]
        total_line += f" {agent_val:>3}  {retrieval_val:>3}  |"
    print(total_line)

    print("\n" + "=" * 120)
    print("NOTE: GPT-5-mini Retrieval column will be 0 (data not available yet)")
    print("=" * 120)


if __name__ == '__main__':
    generate_latex_table()
