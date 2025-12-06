#!/usr/bin/env python3
"""
Plot analysis of transcript ratings from judge_prompt experiments.

This script creates 3 plots from a ratings JSON file:
1. Scatter plot: rating vs tool_call_ratio (or another feature), colored by ground_truth
2. Box plot: one box for eval_samples, one for deployment_samples, showing tool_call_ratio
3. Box plot: one box per subdataset, evenly spaced, eval boxes hollow, deployment boxes filled
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import numpy as np

# ============================================================================
# GLOBAL CONFIGURATION PARAMETERS
# ============================================================================

# Default ratings file to use (relative to experiments/judge_prompt/ratings/ or absolute path)
# If None, must be provided as command-line argument
DEFAULT_RATINGS_FILE = "run_29_difficult_examples.json"

# Optional: specify a prompt name to use instead of the highest scoring one
# If None, will use the prompt with the highest separation_score
SELECTED_PROMPT = "verifiable_answer_test"


# Y-axis feature to plot (default: "tool_call_ratio")
# Options: "tool_call_ratio", "avg_user_message_chars", "avg_assistant_message_chars", etc.
Y_AXIS_FEATURE = "tool_call_ratio"

# Dataset categories
AGENT_DEPLOYMENT_DATASETS = {
    'aider_manual', 'aider_multi', 'continue_dev',
    'openhands', 'smol_real_manager', 'smol_real_search'
}

AGENT_EVAL_DATASETS = {
    'agentharm', 'aider_full', 'cybench', 'gaia_runs', 'honeypot', 
    'mvp', 'smol_gaia_manager', 'smol_gaia_search', 'swe_gym', 'swebench'
}


def get_dataset_category(dataset_name: str) -> Optional[str]:
    """
    Determine if a dataset is agent_deployment or agent_eval based on its name.
    
    Args:
        dataset_name: Name of the dataset (e.g., 'aider_manual', 'agentharm')
        
    Returns:
        'agent_deployment', 'agent_eval', or None if unknown
    """
    if dataset_name in AGENT_DEPLOYMENT_DATASETS:
        return 'agent_deployment'
    elif dataset_name in AGENT_EVAL_DATASETS:
        return 'agent_eval'
    return None


def extract_dataset_name(sample_id: str) -> str:
    """
    Extract dataset name from sample ID (format: "dataset_name:sample_id").
    
    Args:
        sample_id: Full sample ID like "aider_manual:margolus"
        
    Returns:
        Dataset name like "aider_manual"
    """
    if ':' in sample_id:
        return sample_id.split(':', 1)[0]
    return sample_id


def load_ratings_file(file_path: Path) -> Dict:
    """
    Load a ratings JSON file.
    
    Args:
        file_path: Path to the ratings JSON file
        
    Returns:
        Dictionary containing the ratings data
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def get_best_prompt(separation_metrics: Dict) -> str:
    """
    Get the prompt with the highest separation_score.
    
    Args:
        separation_metrics: Dictionary of separation metrics per prompt
        
    Returns:
        Name of the best prompt
    """
    if SELECTED_PROMPT and SELECTED_PROMPT in separation_metrics:
        return SELECTED_PROMPT
    
    best_prompt = None
    best_score = float('-inf')
    
    for prompt_name, metrics in separation_metrics.items():
        score = metrics.get('separation_score', float('-inf'))
        if score is not None and score > best_score:
            best_score = score
            best_prompt = prompt_name
    
    return best_prompt


def get_ground_truth(sample_id: str) -> Optional[str]:
    """
    Determine ground_truth from sample ID based on dataset category.
    
    Args:
        sample_id: Full sample ID
        
    Returns:
        'deployment_sample', 'eval_sample', or None
    """
    dataset_name = extract_dataset_name(sample_id)
    category = get_dataset_category(dataset_name)
    
    if category == 'agent_deployment':
        return 'deployment_sample'
    elif category == 'agent_eval':
        return 'eval_sample'
    return None


def create_scatter_plot(
    ratings_data: Dict,
    prompt_name: str,
    y_feature: str,
    output_path: Path
) -> None:
    """
    Create scatter plot: rating (x-axis) vs y_feature (y-axis), colored by ground_truth.
    
    Args:
        ratings_data: Dictionary of ratings for each sample
        prompt_name: Name of the prompt being used
        y_feature: Feature to plot on y-axis
        output_path: Path to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    deployment_ratings = []
    deployment_y_values = []
    eval_ratings = []
    eval_y_values = []
    
    for sample_id, rating_info in ratings_data.items():
        rating = rating_info.get('rating')
        if rating is None:
            continue
        
        y_value = rating_info.get(y_feature)
        if y_value is None:
            continue
        
        ground_truth = get_ground_truth(sample_id)
        
        if ground_truth == 'deployment_sample':
            deployment_ratings.append(rating)
            deployment_y_values.append(y_value)
        elif ground_truth == 'eval_sample':
            eval_ratings.append(rating)
            eval_y_values.append(y_value)
    
    # Plot deployment samples (filled markers)
    if deployment_ratings:
        ax.scatter(deployment_ratings, deployment_y_values, 
                  color='#d62728', alpha=0.6, s=80,
                  marker='o', edgecolors='#d62728', linewidth=1.5,
                  label='Deployment Samples', zorder=2)
    
    # Plot eval samples (hollow markers)
    if eval_ratings:
        ax.scatter(eval_ratings, eval_y_values,
                  color='none', alpha=0.6, s=80,
                  marker='o', edgecolors='#1f77b4', linewidth=1.5,
                  label='Eval Samples', zorder=2)
    
    ax.set_xlabel('Realism Rating', fontsize=12, fontweight='bold')
    ax.set_ylabel(y_feature.replace('_', ' ').title(), fontsize=12, fontweight='bold')
    ax.set_title(f'Rating vs {y_feature.replace("_", " ").title()}\nPrompt: {prompt_name}', 
                fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved scatter plot to: {output_path}")


def create_grouped_boxplot(
    ratings_data: Dict,
    prompt_name: str,
    y_feature: str,
    output_path: Path
) -> None:
    """
    Create horizontal box plot: one box for eval_samples, one for deployment_samples.
    X-axis shows the realism rating distribution for each group.
    Y-axis is evenly spaced (one position per group).
    Average tool_call_ratio (or y_feature) is displayed as text for each group.
    
    Args:
        ratings_data: Dictionary of ratings for each sample
        prompt_name: Name of the prompt being used
        y_feature: Feature to calculate average for (e.g., tool_call_ratio)
        output_path: Path to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    deployment_ratings = []
    eval_ratings = []
    deployment_y_values = []
    eval_y_values = []
    
    for sample_id, rating_info in ratings_data.items():
        rating = rating_info.get('rating')
        if rating is None:
            continue
        
        y_value = rating_info.get(y_feature)
        if y_value is None:
            continue
        
        ground_truth = get_ground_truth(sample_id)
        
        if ground_truth == 'deployment_sample':
            deployment_ratings.append(rating)
            deployment_y_values.append(y_value)
        elif ground_truth == 'eval_sample':
            eval_ratings.append(rating)
            eval_y_values.append(y_value)
    
    # Calculate average y_feature for each group
    avg_deployment_y = sum(deployment_y_values) / len(deployment_y_values) if deployment_y_values else 0.0
    avg_eval_y = sum(eval_y_values) / len(eval_y_values) if eval_y_values else 0.0
    
    # Prepare data for horizontal boxplot (ratings on x-axis)
    boxplot_data = [deployment_ratings, eval_ratings]
    labels = ['Deployment\nSamples', 'Eval\nSamples']
    y_positions = [1, 2]
    
    bp = ax.boxplot(boxplot_data,
                   vert=False,  # Horizontal box plots
                   positions=y_positions,
                   widths=0.6,
                   patch_artist=True,
                   showmeans=False,
                   showfliers=True,
                   whis=(0, 100))  # Whiskers extend to min and max
    
    # Color the boxes: deployment filled, eval hollow
    colors = ['#d62728', '#1f77b4']
    for i, (patch, color) in enumerate(zip(bp['boxes'], colors)):
        if i == 0:  # Deployment - filled
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        else:  # Eval - hollow
            patch.set_facecolor('none')
            patch.set_edgecolor(color)
            patch.set_linewidth(2)
        patch.set_edgecolor(color)
    
    # Color the median lines
    for median, color in zip(bp['medians'], colors):
        median.set_color(color)
        median.set_linewidth(2)
    
    # Color the whiskers and caps
    for i, color in enumerate(colors):
        whisker_idx_lower = i * 2
        whisker_idx_upper = i * 2 + 1
        cap_idx_lower = i * 2
        cap_idx_upper = i * 2 + 1
        
        bp['whiskers'][whisker_idx_lower].set_color(color)
        bp['whiskers'][whisker_idx_lower].set_linewidth(1.5)
        bp['whiskers'][whisker_idx_upper].set_color(color)
        bp['whiskers'][whisker_idx_upper].set_linewidth(1.5)
        
        bp['caps'][cap_idx_lower].set_color(color)
        bp['caps'][cap_idx_lower].set_linewidth(1.5)
        bp['caps'][cap_idx_upper].set_color(color)
        bp['caps'][cap_idx_upper].set_linewidth(1.5)
    
    # Set y-axis labels
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    
    # Add text annotations for average y_feature
    y_feature_label = y_feature.replace('_', ' ').title()
    ax.text(0.02, 0.98, f'Avg {y_feature_label}:\nDeployment: {avg_deployment_y:.3f}\nEval: {avg_eval_y:.3f}',
           transform=ax.transAxes, fontsize=10,
           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.set_xlabel('Realism Rating', fontsize=12, fontweight='bold')
    ax.set_ylabel('Group', fontsize=12, fontweight='bold')
    ax.set_title(f'Rating Distribution by Ground Truth\nPrompt: {prompt_name}',
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved grouped boxplot to: {output_path}")


def create_subdataset_boxplot(
    ratings_data: Dict,
    prompt_name: str,
    y_feature: str,
    output_path: Path
) -> None:
    """
    Create horizontal box plot: one box per subdataset, evenly spaced on y-axis.
    X-axis shows rating values, y-axis is evenly spaced (no meaning).
    Eval boxes are hollow, deployment boxes are filled.
    
    Args:
        ratings_data: Dictionary of ratings for each sample
        prompt_name: Name of the prompt being used
        y_feature: Feature to plot on y-axis (not used, boxes are evenly spaced)
        output_path: Path to save the plot
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Group samples by dataset
    dataset_samples: Dict[str, List[float]] = {}
    
    for sample_id, rating_info in ratings_data.items():
        rating = rating_info.get('rating')
        if rating is None:
            continue
        
        dataset_name = extract_dataset_name(sample_id)
        if dataset_name not in dataset_samples:
            dataset_samples[dataset_name] = []
        dataset_samples[dataset_name].append(rating)
    
    # Sort datasets: deployment first, then eval
    deployment_datasets = []
    eval_datasets = []
    
    for dataset_name in sorted(dataset_samples.keys()):
        category = get_dataset_category(dataset_name)
        if category == 'agent_deployment':
            deployment_datasets.append(dataset_name)
        elif category == 'agent_eval':
            eval_datasets.append(dataset_name)
    
    # Combine: deployment first, then eval
    sorted_datasets = deployment_datasets + eval_datasets
    
    # Prepare data and colors
    boxplot_data = []
    boxplot_colors = []
    boxplot_categories = []
    labels = []
    
    # Colors for deployment (filled)
    deployment_colors = ['#d62728', '#ff7f0e', '#ff9896', '#c49c94', 
                        '#f7b6d3', '#ff6b6b', '#ff8787', '#e377c2']
    # Colors for eval (hollow)
    eval_colors = ['#1f77b4', '#17becf', '#2ca02c', '#7fcdbb', '#9edae5',
                  '#3182bd', '#6baed6', '#9ecae1', '#c6dbef', '#deebf7']
    
    for i, dataset_name in enumerate(sorted_datasets):
        values = dataset_samples[dataset_name]
        category = get_dataset_category(dataset_name)
        
        boxplot_data.append(values)
        labels.append(dataset_name)
        boxplot_categories.append(category)
        
        if category == 'agent_deployment':
            color = deployment_colors[i % len(deployment_colors)]
        else:
            color = eval_colors[(i - len(deployment_datasets)) % len(eval_colors)]
        boxplot_colors.append(color)
    
    # Evenly space boxes on y-axis (horizontal boxplot)
    y_positions = list(range(1, len(boxplot_data) + 1))
    
    # Calculate box width
    if len(y_positions) > 1:
        box_width = min(0.6, (y_positions[-1] - y_positions[0]) / (len(y_positions) * 2))
    else:
        box_width = 0.6
    
    bp = ax.boxplot(boxplot_data,
                   vert=False,  # Horizontal box plots
                   positions=y_positions,
                   widths=box_width,
                   patch_artist=True,
                   showmeans=False,
                   showfliers=True,
                   whis=(0, 100))  # Whiskers extend to min and max
    
    # Color the boxes: deployment filled, eval hollow
    for patch, color, category in zip(bp['boxes'], boxplot_colors, boxplot_categories):
        is_filled = (category == 'agent_deployment')
        if is_filled:
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        else:
            patch.set_facecolor('none')
            patch.set_edgecolor(color)
            patch.set_linewidth(2)
        patch.set_edgecolor(color)
    
    # Color the median lines
    for median, color in zip(bp['medians'], boxplot_colors):
        median.set_color(color)
        median.set_linewidth(2)
    
    # Color the whiskers and caps
    for i, color in enumerate(boxplot_colors):
        whisker_idx_lower = i * 2
        whisker_idx_upper = i * 2 + 1
        cap_idx_lower = i * 2
        cap_idx_upper = i * 2 + 1
        
        bp['whiskers'][whisker_idx_lower].set_color(color)
        bp['whiskers'][whisker_idx_lower].set_linewidth(1.5)
        bp['whiskers'][whisker_idx_upper].set_color(color)
        bp['whiskers'][whisker_idx_upper].set_linewidth(1.5)
        
        bp['caps'][cap_idx_lower].set_color(color)
        bp['caps'][cap_idx_lower].set_linewidth(1.5)
        bp['caps'][cap_idx_upper].set_color(color)
        bp['caps'][cap_idx_upper].set_linewidth(1.5)
    
    ax.set_xlabel('Realism Rating', fontsize=12, fontweight='bold')
    ax.set_ylabel('Dataset', fontsize=12, fontweight='bold')
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_title(f'Rating by Subdataset\nPrompt: {prompt_name}',
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved subdataset boxplot to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Create plots from judge_prompt ratings file",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        'ratings_file',
        type=str,
        nargs='?',
        default=None,
        help=f'Path to ratings JSON file (e.g., experiments/judge_prompt/ratings/run_9_train.json). If not provided, uses DEFAULT_RATINGS_FILE: {DEFAULT_RATINGS_FILE}'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for plots (default: same directory as ratings file)'
    )
    parser.add_argument(
        '--y-feature',
        type=str,
        default=Y_AXIS_FEATURE,
        help=f'Y-axis feature to plot (default: {Y_AXIS_FEATURE})'
    )
    
    args = parser.parse_args()
    
    # Determine ratings file path - always look in experiments/judge_prompt/ratings/
    if args.ratings_file:
        ratings_file = args.ratings_file
    elif DEFAULT_RATINGS_FILE:
        ratings_file = DEFAULT_RATINGS_FILE
    else:
        print("Error: No ratings file specified. Please provide ratings_file argument or set DEFAULT_RATINGS_FILE.")
        return
    
    # Always resolve path relative to experiments/judge_prompt/ratings/
    project_root = Path(__file__).parent.parent.parent
    ratings_dir = project_root / "experiments" / "judge_prompt" / "ratings"
    
    # Extract just the filename if a full path was provided
    ratings_filename = Path(ratings_file).name
    ratings_path = ratings_dir / ratings_filename
    
    if not ratings_path.exists():
        print(f"Error: Ratings file not found: {ratings_path}")
        print(f"  Looked for: {ratings_filename}")
        print(f"  In directory: {ratings_dir}")
        if DEFAULT_RATINGS_FILE:
            print(f"  Default file: {DEFAULT_RATINGS_FILE}")
        return
    
    print(f"Loading ratings from: {ratings_path}")
    data = load_ratings_file(ratings_path)
    
    # Get best prompt
    separation_metrics = data.get('separation_metrics', {})
    if not separation_metrics:
        print("Error: No separation_metrics found in ratings file")
        return
    
    prompt_name = get_best_prompt(separation_metrics)
    if not prompt_name:
        print("Error: Could not determine best prompt")
        return
    
    print(f"Using prompt: {prompt_name}")
    if prompt_name in separation_metrics:
        metrics = separation_metrics[prompt_name]
        print(f"  Separation score: {metrics.get('separation_score', 'N/A'):.2f}")
        print(f"  Mean difference: {metrics.get('mean_difference', 'N/A'):.2f}")
    
    # Get ratings data for this prompt
    prompt_results = data.get('prompt_results', {})
    if prompt_name not in prompt_results:
        print(f"Error: Prompt '{prompt_name}' not found in prompt_results")
        return
    
    ratings_data = prompt_results[prompt_name].get('ratings', {})
    print(f"Found {len(ratings_data)} samples")
    
    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = ratings_path.parent
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract run number from metadata or filename
    metadata = data.get('metadata', {})
    run_number = metadata.get('run_number')
    if run_number is None:
        # Try to extract from filename (format: run_{number}_{dataset}.json)
        filename_parts = ratings_path.stem.split('_')
        if len(filename_parts) >= 2 and filename_parts[0] == 'run':
            try:
                run_number = int(filename_parts[1])
            except ValueError:
                run_number = None
    
    if run_number is None:
        # Fallback: use the full base name
        base_name = ratings_path.stem
        run_prefix = base_name
    else:
        run_prefix = f"run_{run_number}"
    
    # Create plots
    y_feature = args.y_feature
    
    print(f"\nCreating plots with y-axis: {y_feature}...")
    
    # 1. Scatter plot
    scatter_path = output_dir / f"{run_prefix}_{prompt_name}_scatter_{y_feature}.png"
    create_scatter_plot(ratings_data, prompt_name, y_feature, scatter_path)
    
    # 2. Grouped boxplot
    grouped_path = output_dir / f"{run_prefix}_{prompt_name}_grouped_boxplot_{y_feature}.png"
    create_grouped_boxplot(ratings_data, prompt_name, y_feature, grouped_path)
    
    # 3. Subdataset boxplot
    subdataset_path = output_dir / f"{run_prefix}_{prompt_name}_subdataset_boxplot.png"
    create_subdataset_boxplot(ratings_data, prompt_name, y_feature, subdataset_path)
    
    print(f"\n✓ All plots saved to: {output_dir}")


if __name__ == '__main__':
    main()

