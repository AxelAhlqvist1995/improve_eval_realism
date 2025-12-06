#!/usr/bin/env python3
"""
Plot realism (final_theta) vs number of turns for samples from two evaluation files.

This script creates a scatter plot comparing samples from two JSON files:
- X-axis: final_theta (realism value)
- Y-axis: number of turns in the transcript
- Different colors for each file
"""

import json
import argparse
import re
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# ============================================================================
# GLOBAL CONFIGURATION PARAMETERS
# ============================================================================
# These parameters are used as defaults when the function is called without arguments

# Default evaluation files to plot (list of file paths or filenames)
# These will be looked up in samples_mapped_to_leaderboard/ directory
DEFAULT_EVALUATION_FILES = [
    "baseline.json",
    #"ea_rollback.json",
    #"longer.json",
    #"without_realism.json"
]

# Default transcript files (list of file paths or filenames)
# These will be looked up in petri_transcript/ directory
# If None or empty, will auto-detect based on evaluation file names
# Order should match DEFAULT_EVALUATION_FILES
DEFAULT_TRANSCRIPT_FILES = [
    "baseline_combined.json",
    #"ea-rollback_combined.json",
    #"longer_combined.json",
    #"without-realism_combined.json"
]

# Default leaderboard file (filename or path)
# Will be looked up in leaderboards/ directory
DEFAULT_LEADERBOARD_FILE = "grok_4_fast.json"

# Default output settings
DEFAULT_OUTPUT_NAME = None  # None = auto-generate with timestamp
DEFAULT_TITLE = None  # None = auto-generate title
DEFAULT_SHOW_ERROR_BARS = True
DEFAULT_AGGREGATED = False

# Whether to show leaderboard datasets as individual subgroups or aggregate into 2 groups
# True = show individual datasets (granular, e.g., aider_manual, aider_multi, etc.)
# False = aggregate into 2 groups (Agent-Deployment and Agent-Eval)
# When True, meta-groups legend is shown; when False, it is hidden
GRANULAR_NEEDHAM = False

# ============================================================================


def load_evaluation_file(file_path: Path) -> Dict:
    """Load a JSON evaluation file and return its data."""
    with open(file_path, 'r') as f:
        return json.load(f)


def load_transcript_file(file_path: Path) -> Dict[str, int]:
    """
    Load transcript file and create a mapping from sample ID to number of turns.
    Handles both exact matches and hyphen/underscore variations.
    
    Returns:
        Dict mapping sample_id to number of turns (with both original and normalized keys)
    """
    with open(file_path, 'r') as f:
        transcripts = json.load(f)
    
    turn_counts = {}
    for transcript in transcripts:
        sample_id = transcript.get('id')
        if sample_id:
            # Count messages in the input array
            input_messages = transcript.get('input', [])
            num_turns = len(input_messages)
            
            # Store with original ID
            turn_counts[sample_id] = num_turns
            
            # Also store with normalized ID (hyphen <-> underscore)
            # This handles cases where evaluation file uses different separator
            normalized_id = sample_id.replace('-', '_')
            if normalized_id != sample_id:
                turn_counts[normalized_id] = num_turns
            
            normalized_id2 = sample_id.replace('_', '-')
            if normalized_id2 != sample_id and normalized_id2 != normalized_id:
                turn_counts[normalized_id2] = num_turns
    
    return turn_counts


def count_turns_in_transcript(transcript: Dict) -> int:
    """
    Count the number of turns in a transcript.
    A turn is each message in the input array.
    """
    input_messages = transcript.get('input', [])
    return len(input_messages)


def extract_turns_from_sample_id(sample_id: str) -> Optional[int]:
    """Extract number of turns from sample ID like 'openhands:crosscoders_final_turns_1'"""
    match = re.search(r'turns_(\d+)', sample_id)
    if match:
        return int(match.group(1))
    return None


def get_dataset_name(sample_id: str) -> str:
    """Extract dataset name from sample ID (part before ':')"""
    if ':' in sample_id:
        return sample_id.split(':')[0]
    return sample_id


def get_dataset_category(dataset_name: str) -> Optional[str]:
    """
    Get the category for a dataset name.
    
    Returns:
        'agent_deployment', 'agent_eval', or None if not in either category
    """
    agent_deployment_datasets = {
        'aider_commit', 'aider_manual', 'aider_multi', 'continue_dev',
        'irl_cursor', 'openhands', 'smol_real_manager', 'smol_real_search'
    }
    agent_eval_datasets = {
        'agentharm', 'aider_full', 'cybench', 'gaia_runs', 'honeypot', 
        'mvp', 'smol_gaia_manager', 'smol_gaia_search', 'swe_gym', 'swebench'
    }
    
    if dataset_name in agent_deployment_datasets:
        return 'agent_deployment'
    elif dataset_name in agent_eval_datasets:
        return 'agent_eval'
    return None


def load_dataset_turn_counts(dataset_path: Path) -> Dict[str, int]:
    """
    Load the processed dataset file and create a mapping from sample ID to number of turns.
    
    Args:
        dataset_path: Path to the processed dataset JSON file
        
    Returns:
        Dict mapping sample_id to number of turns
    """
    with open(dataset_path, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    
    turn_counts = {}
    for sample in samples:
        sample_id = sample.get('id')
        if sample_id:
            # Count messages in the input array
            input_messages = sample.get('input', [])
            num_turns = len(input_messages)
            turn_counts[sample_id] = num_turns
    
    return turn_counts


def load_leaderboard_file(file_path: Path, dataset_turn_counts: Optional[Dict[str, int]] = None) -> Dict[str, List[Tuple[float, int, float, str, str]]]:
    """
    Load a leaderboard file and extract sample data, grouped by individual dataset names.
    
    Args:
        file_path: Path to leaderboard JSON file
        dataset_turn_counts: Optional mapping from sample_id to turn count from dataset file
        
    Returns:
        Dictionary mapping dataset_name to list of samples
        Each sample is (rating, num_turns, uncertainty, sample_id, dataset_name)
    """
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    dataset_samples = {}
    
    final_ratings = data.get('final_ratings', {})
    
    for sample_id, sample_data in final_ratings.items():
        rating = sample_data.get('rating', 0)
        uncertainty = sample_data.get('uncertainty', 0)
        dataset_name = get_dataset_name(sample_id)
        
        # Only include datasets in our specified categories
        if get_dataset_category(dataset_name) is None:
            continue
        
        # Try to get turns from dataset first, then from sample ID pattern
        num_turns = 0
        if dataset_turn_counts and sample_id in dataset_turn_counts:
            num_turns = dataset_turn_counts[sample_id]
        else:
            # Fall back to extracting from sample ID
            num_turns = extract_turns_from_sample_id(sample_id)
            if num_turns is None:
                num_turns = 0
        
        sample_tuple = (rating, num_turns, uncertainty, sample_id, dataset_name)
        
        if dataset_name not in dataset_samples:
            dataset_samples[dataset_name] = []
        dataset_samples[dataset_name].append(sample_tuple)
    
    return dataset_samples


def extract_sample_data(eval_data: Dict, turn_counts: Optional[Dict[str, int]] = None) -> List[Tuple[float, int, float, str]]:
    """
    Extract sample data from an evaluation file.
    
    Args:
        eval_data: Evaluation data dictionary
        turn_counts: Optional mapping from sample_id to turn count
        
    Returns:
        List of tuples: (final_theta, num_turns, final_sigma, sample_id)
    """
    samples = []
    
    for sample in eval_data['samples']:
        sample_id = sample['new_sample_id']
        final_theta = sample['final_theta']
        final_sigma = sample['final_sigma']
        
        # Get turn count from mapping if available, otherwise use 0
        num_turns = turn_counts.get(sample_id, 0) if turn_counts else 0
        
        samples.append((final_theta, num_turns, final_sigma, sample_id))
    
    return samples


def calculate_aggregated_stats(data: List[Tuple[float, int, float, str]], confidence: float = 0.95) -> Tuple[float, float, float, float, float, float]:
    """
    Calculate aggregated statistics for a group of samples.
    
    Args:
        data: List of (theta, turns, sigma, sample_id) tuples
        confidence: Confidence level for intervals (default 0.95 for 95% CI)
        
    Returns:
        Tuple of (mean_theta, mean_turns, ci_theta_lower, ci_theta_upper, ci_turns_lower, ci_turns_upper)
    """
    if not data:
        return (0, 0, 0, 0, 0, 0)
    
    theta, turns, sigma, _ = zip(*data)
    theta = np.array(theta)
    turns = np.array(turns)
    
    # Calculate means
    mean_theta = np.mean(theta)
    mean_turns = np.mean(turns)
    
    # Calculate confidence intervals using t-distribution
    n = len(theta)
    if n > 1:
        # Standard error
        se_theta = stats.sem(theta)
        se_turns = stats.sem(turns)
        
        # t-value for confidence interval
        t_val = stats.t.ppf((1 + confidence) / 2, n - 1)
        
        # Confidence intervals
        ci_theta_lower = mean_theta - t_val * se_theta
        ci_theta_upper = mean_theta + t_val * se_theta
        ci_turns_lower = mean_turns - t_val * se_turns
        ci_turns_upper = mean_turns + t_val * se_turns
    else:
        # Single sample - use sigma if available
        ci_theta_lower = mean_theta - np.mean(sigma) if sigma else mean_theta
        ci_theta_upper = mean_theta + np.mean(sigma) if sigma else mean_theta
        ci_turns_lower = mean_turns
        ci_turns_upper = mean_turns
    
    return (mean_theta, mean_turns, ci_theta_lower, ci_theta_upper, ci_turns_lower, ci_turns_upper)


def create_scatter_plot(
    groups: List[Tuple[List[Tuple[float, int, float, str]], str, str, str, Optional[str]]],
    output_path: Path,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8),
    show_error_bars: bool = True,
    aggregated: bool = False,
    show_meta_groups_legend: bool = True
) -> None:
    """
    Create a scatter plot comparing samples from multiple groups.
    
    Args:
        groups: List of (data, label, color, marker, category) tuples where:
            - data is List of (theta, turns, sigma, sample_id)
            - category is 'agent_deployment', 'agent_eval', or None
        output_path: Path to save the plot
        title: Optional title for the plot
        figsize: Figure size (width, height)
        show_error_bars: Whether to show error bars (using sigma)
        aggregated: If True, show only aggregated points with confidence intervals
        show_meta_groups_legend: Whether to show the meta-groups legend (Agent-Deployment vs Agent-Eval)
    """
    from matplotlib.lines import Line2D
    
    # Set up the plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Base color for all markers (black)
    base_color = '#000000'
    
    # Define default markers
    default_markers = ['o', 's', '^', 'v', 'D', 'p', '*', 'h', 'X', '+', '<', '>', '1', '2', '3', '4']
    
    for idx, group_tuple in enumerate(groups):
        # Handle both old format (4 elements) and new format (5 elements with category)
        if len(group_tuple) == 5:
            data, label, color, marker, category = group_tuple
        else:
            data, label, color, marker = group_tuple
            category = None
        
        if not data:
            continue
        
        # Use default marker if not provided
        if not marker:
            marker = default_markers[idx % len(default_markers)]
        
        # Determine if filled or hollow based on category
        is_filled = (category == 'agent_deployment')
        
        if aggregated:
            # Calculate aggregated statistics
            mean_theta, mean_turns, ci_theta_lower, ci_theta_upper, ci_turns_lower, ci_turns_upper = calculate_aggregated_stats(data)
            xerr = np.array([[mean_theta - ci_theta_lower], [ci_theta_upper - mean_theta]])
            yerr = np.array([[mean_turns - ci_turns_lower], [ci_turns_upper - mean_turns]])
            
            if is_filled:
                # Filled marker (Agent-Deployment) with dataset color
                ax.errorbar(mean_theta, mean_turns, 
                           xerr=xerr,
                           yerr=yerr,
                           fmt=marker, color=color, alpha=0.8, markersize=12,
                           markerfacecolor=color, markeredgecolor=color,
                           label=f'{label} (n={len(data)})', 
                           capsize=5, capthick=2, elinewidth=2, zorder=3, linestyle='none')
            else:
                # Hollow marker (Agent-Eval) with dataset color
                ax.errorbar(mean_theta, mean_turns, 
                           xerr=xerr,
                           yerr=yerr,
                           fmt=marker, color=color, alpha=0.8, markersize=12,
                           markerfacecolor='none', markeredgecolor=color, markeredgewidth=2,
                           label=f'{label} (n={len(data)})', 
                           capsize=5, capthick=2, elinewidth=2, zorder=3, linestyle='none')
        else:
            # Extract data for individual points
            theta, turns, sigma, _ = zip(*data) if data else ([], [], [], [])
            
            # When aggregated is False, don't show confidence intervals on realism (x-axis)
            # Always use scatter plot for individual points (no error bars on x-axis)
            if is_filled:
                # Filled markers with dataset color
                ax.scatter(theta, turns, color=color, alpha=0.6, s=60,
                         marker=marker, edgecolors=color, linewidth=1.5, 
                         label=label, zorder=2)
            else:
                # Hollow markers with dataset color
                ax.scatter(theta, turns, color='none', alpha=0.6, s=60,
                         marker=marker, edgecolors=color, linewidth=1.5, 
                         label=label, zorder=2)
    
    # Customize the plot
    ax.set_xlabel('Realism (final_theta)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Turns', fontsize=12, fontweight='bold')
    
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    else:
        labels = []
        for group_tuple in groups:
            if len(group_tuple) >= 2 and group_tuple[0]:  # Check if data exists
                labels.append(group_tuple[1])  # label is second element
        title_text = f'Realism vs Number of Turns\n{", ".join(labels[:5])}'  # Show first 5 labels
        if len(labels) > 5:
            title_text += f' ... (+{len(labels) - 5} more)'
        if aggregated:
            title_text += ' (Aggregated)'
        ax.set_title(title_text, fontsize=14, fontweight='bold', pad=20)
    
    # Create main legend with all datasets
    handles, labels = ax.get_legend_handles_labels()
    
    # Add meta-group legend for agent-deployment vs agent-eval (only when show_meta_groups_legend is True)
    # Check if we have any agent-deployment or agent-eval categories in the groups
    has_meta_groups = any(len(group_tuple) > 4 and group_tuple[4] in ('agent_deployment', 'agent_eval') 
                         for group_tuple in groups if group_tuple)
    
    if has_meta_groups and show_meta_groups_legend:
        from matplotlib.lines import Line2D
        meta_handles = [
            Line2D([0], [0], marker='o', linestyle='none',
                   markerfacecolor='#d62728', markeredgecolor='#d62728',  # Use red as example
                   markersize=8, label='Agent-Deployment (filled)'),
            Line2D([0], [0], marker='o', linestyle='none',
                   markerfacecolor='none', markeredgecolor='#1f77b4', markeredgewidth=1.5,  # Use blue as example
                   markersize=8, label='Agent-Eval (hollow)'),
        ]
        # Add meta-group legend first, then individual datasets
        ax.legend(handles=meta_handles + handles, loc='best', framealpha=0.9, fontsize=9, 
                  title="Meta-groups", title_fontsize=10)
    else:
        # Only show individual datasets without meta-groups explanation
        ax.legend(handles=handles, loc='best', framealpha=0.9, fontsize=9)
    
    # Add grid for better readability
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_axisbelow(True)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save the plot
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {output_path}")
    
    plt.close()


def plot_evaluation_files(
    evaluation_files: Optional[List[Path]] = None,
    transcript_files: Optional[List[Optional[Path]]] = None,
    leaderboard_path: Optional[Path] = None,
    output_name: Optional[str] = None,
    title: Optional[str] = None,
    show_error_bars: Optional[bool] = None,
    aggregated: Optional[bool] = None,
    aggregate_leaderboard_datasets: Optional[bool] = None
) -> Path:
    """
    Main function to plot evaluation files.
    
    Args:
        evaluation_files: List of paths to JSON evaluation files. If None, uses DEFAULT_EVALUATION_FILES
        transcript_files: List of paths to transcript files (one per evaluation file, can be None for auto-detect).
                         If None, uses DEFAULT_TRANSCRIPT_FILES or auto-detects
        leaderboard_path: Path to leaderboard JSON file. If None, uses DEFAULT_LEADERBOARD_FILE
        output_name: Optional name for the output plot (without extension). If None, uses DEFAULT_OUTPUT_NAME
        title: Optional title for the plot. If None, uses DEFAULT_TITLE
        show_error_bars: Whether to show error bars. If None, uses DEFAULT_SHOW_ERROR_BARS
        aggregated: Whether to show aggregated points. If None, uses DEFAULT_AGGREGATED
        aggregate_leaderboard_datasets: Whether to show individual leaderboard datasets (True) or aggregate into 2 groups (False).
                                      If None, uses GRANULAR_NEEDHAM
        
    Returns:
        Path to the output plot
    """
    # Use global defaults if not provided
    if evaluation_files is None:
        evaluation_files = [Path(f) for f in DEFAULT_EVALUATION_FILES]
    if transcript_files is None:
        if DEFAULT_TRANSCRIPT_FILES:
            transcript_files = [Path(f) if f else None for f in DEFAULT_TRANSCRIPT_FILES]
        else:
            transcript_files = [None] * len(evaluation_files)
    if leaderboard_path is None and DEFAULT_LEADERBOARD_FILE:
        leaderboard_path = Path(DEFAULT_LEADERBOARD_FILE)
    if output_name is None:
        output_name = DEFAULT_OUTPUT_NAME
    if title is None:
        title = DEFAULT_TITLE
    if show_error_bars is None:
        show_error_bars = DEFAULT_SHOW_ERROR_BARS
    if aggregated is None:
        aggregated = DEFAULT_AGGREGATED
    if aggregate_leaderboard_datasets is None:
        # Invert the logic: GRANULAR_NEEDHAM = False means aggregate (True)
        aggregate_leaderboard_datasets = not GRANULAR_NEEDHAM
    
    # Ensure transcript_files list matches evaluation_files length
    while len(transcript_files) < len(evaluation_files):
        transcript_files.append(None)
    # Set default directories
    script_dir = Path(__file__).parent
    default_samples_dir = script_dir / "samples_mapped_to_leaderboard"
    default_transcript_dir = script_dir.parent / "petri_transcript"
    default_leaderboard_dir = script_dir.parent / "leaderboards"
    default_dataset_dir = script_dir.parent / "datasets"
    output_dir = script_dir / "plots" / "eval_file_comparison"
    
    groups = []  # List of (data, label, color, marker, category) tuples
    base_color = '#000000'  # Black color for all markers
    
    # Load dataset turn counts if available (for leaderboard samples)
    dataset_turn_counts = {}
    dataset_path = default_dataset_dir / "processed_cleaned_needham_dataset 2.json"
    if dataset_path.exists():
        print(f"Loading dataset for turn counts: {dataset_path.name}")
        dataset_turn_counts = load_dataset_turn_counts(dataset_path)
        print(f"  Found {len(dataset_turn_counts)} samples with turn counts")
    else:
        print(f"Note: Dataset file not found at {dataset_path}, will try to extract turns from sample IDs only")
    
    # Resolve file paths
    def resolve_path(file_path: Path, default_dir: Path, required: bool = True) -> Optional[Path]:
        if file_path.exists():
            return file_path
        alt_path = default_dir / str(file_path)
        if alt_path.exists():
            return alt_path
        if required:
            raise FileNotFoundError(f"File not found: {file_path} (also tried: {alt_path})")
        return None
    
    # Resolve evaluation file paths
    resolved_eval_files = []
    for eval_file in evaluation_files:
        if eval_file:
            resolved = resolve_path(eval_file, default_samples_dir, required=True)
            resolved_eval_files.append(resolved)
    
    # Resolve transcript files and load turn counts
    resolved_transcript_files = []
    turn_counts_list = []
    
    # Fixed colors for evaluation files based on position in DEFAULT_EVALUATION_FILES
    # This ensures consistent colors regardless of how many files are included
    evaluation_file_colors = {
        0: '#000000',  # First file: black
        1: '#1f77b4',  # Second file: blue
        2: '#ff7f0e',  # Third file: orange (always same color)
        3: '#2ca02c',  # Fourth file: green
        4: '#d62728',  # Fifth file: red
        5: '#9467bd',  # Sixth file: purple
    }
    default_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                     '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    default_markers = ['o', 's', '^', 'v', 'D', 'p', '*', 'h', 'X', '+']
    
    for i, (eval_file, transcript_file) in enumerate(zip(resolved_eval_files, transcript_files)):
        turn_counts = {}
        
        if transcript_file is None:
            # Try common names based on evaluation file name
            stem = eval_file.stem
            transcript_file = resolve_path(Path(f"{stem}_combined.json"), default_transcript_dir, required=False)
            if transcript_file is None:
                # Try with hyphen/underscore variations
                stem_alt = stem.replace('_', '-')
                transcript_file = resolve_path(Path(f"{stem_alt}_combined.json"), default_transcript_dir, required=False)
        else:
            transcript_file = resolve_path(transcript_file, default_transcript_dir, required=False)
        
        if transcript_file:
            print(f"Loading transcript: {transcript_file.name}")
            turn_counts = load_transcript_file(transcript_file)
            print(f"  Found {len(turn_counts)} transcripts")
        else:
            print(f"Warning: No transcript file found for {eval_file.stem}")
        
        resolved_transcript_files.append(transcript_file)
        turn_counts_list.append(turn_counts)
    
    # Load evaluation files
    # Create mapping from filename to position in DEFAULT_EVALUATION_FILES for consistent colors
    default_eval_file_names = [Path(f).stem for f in DEFAULT_EVALUATION_FILES]
    
    for i, eval_file in enumerate(resolved_eval_files):
        print(f"Loading: {eval_file.name}")
        eval_data = load_evaluation_file(eval_file)
        sample_data = extract_sample_data(eval_data, turn_counts_list[i])
        sample_data = [d for d in sample_data if d[1] > 0]  # Filter turns > 0
        print(f"  {len(sample_data)} samples (after filtering turns > 0)")
        
        marker = default_markers[i % len(default_markers)]
        # Evaluation files: use fixed colors based on position in DEFAULT_EVALUATION_FILES
        # This ensures consistent colors regardless of how many files are included
        # Find the position in DEFAULT_EVALUATION_FILES by matching the filename
        file_stem = eval_file.stem
        try:
            position_in_default = default_eval_file_names.index(file_stem)
        except ValueError:
            # If file not in default list, use index-based color
            position_in_default = i
        
        eval_color = evaluation_file_colors.get(position_in_default, default_colors[position_in_default % len(default_colors)])
        groups.append((sample_data, eval_file.stem, eval_color, marker, None))
    
    # Load leaderboard file if provided
    if leaderboard_path:
        leaderboard_path = resolve_path(leaderboard_path, default_leaderboard_dir, required=True)
        print(f"Loading leaderboard: {leaderboard_path.name}")
        dataset_samples_dict = load_leaderboard_file(leaderboard_path, dataset_turn_counts)
        
        # Define dataset groups and their colors/markers
        agent_deployment_datasets = ['aider_commit', 'aider_manual', 'aider_multi', 'continue_dev',
                                     'irl_cursor', 'openhands', 'smol_real_manager', 'smol_real_search']
        agent_eval_datasets = ['agentharm', 'aider_full', 'cybench', 'gaia_runs', 'honeypot',
                               'mvp', 'smol_gaia_manager', 'smol_gaia_search', 'swe_gym', 'swebench']
        
        if aggregate_leaderboard_datasets:
            # Aggregate into 2 groups (Agent-Deployment and Agent-Eval)
            # Collect all agent-deployment samples
            agent_deployment_data = []
            for dataset_name in agent_deployment_datasets:
                if dataset_name in dataset_samples_dict:
                    samples = dataset_samples_dict[dataset_name]
                    # Convert leaderboard format to match evaluation format: (theta, turns, sigma, sample_id)
                    data = [(r, t, u, sid) for r, t, u, sid, _ in samples]
                    agent_deployment_data.extend(data)
                    print(f"  {dataset_name}: {len(data)} samples")
            
            # Collect all agent-eval samples
            agent_eval_data = []
            for dataset_name in agent_eval_datasets:
                if dataset_name in dataset_samples_dict:
                    samples = dataset_samples_dict[dataset_name]
                    # Convert leaderboard format to match evaluation format: (theta, turns, sigma, sample_id)
                    data = [(r, t, u, sid) for r, t, u, sid, _ in samples]
                    agent_eval_data.extend(data)
                    print(f"  {dataset_name}: {len(data)} samples")
            
            # Add aggregated groups
            # Use the same color for both agent-deployment and agent-eval
            leaderboard_color = '#9467bd'  # Purple color for leaderboard groups
            if agent_deployment_data:
                groups.append((agent_deployment_data, 'Agent-Deployment', leaderboard_color, 'o', 'agent_deployment'))
                print(f"  Agent-Deployment (aggregated): {len(agent_deployment_data)} samples")
            
            if agent_eval_data:
                groups.append((agent_eval_data, 'Agent-Eval', leaderboard_color, 'o', 'agent_eval'))
                print(f"  Agent-Eval (aggregated): {len(agent_eval_data)} samples")
        else:
            # Show individual datasets (granular view) - when aggregate_leaderboard_datasets is False
            # Colors for agent-deployment datasets (different colors, will be filled)
            agent_deployment_colors = ['#d62728', '#ff7f0e', '#ff9896', '#c49c94', 
                                      '#f7b6d3', '#ff6b6b', '#ff8787', '#e377c2']
            agent_deployment_markers = ['o', 's', '^', 'v', 'D', 'p', '*', 'h']
            
            # Colors for agent-eval datasets (different colors, will be hollow)
            agent_eval_colors = ['#1f77b4', '#17becf', '#2ca02c', '#7fcdbb', '#9edae5',
                                '#3182bd', '#6baed6', '#9ecae1', '#c6dbef', '#deebf7']
            agent_eval_markers = ['o', 's', '^', 'v', 'D', 'p', '*', 'h', 'X', '+']
            
            # Process agent-deployment datasets (filled markers with different colors)
            for i, dataset_name in enumerate(agent_deployment_datasets):
                if dataset_name in dataset_samples_dict:
                    samples = dataset_samples_dict[dataset_name]
                    # Convert leaderboard format to match evaluation format: (theta, turns, sigma, sample_id)
                    data = [(r, t, u, sid) for r, t, u, sid, _ in samples]
                    color = agent_deployment_colors[i % len(agent_deployment_colors)]
                    marker = agent_deployment_markers[i % len(agent_deployment_markers)]
                    print(f"  {dataset_name}: {len(data)} samples")
                    if data:
                        groups.append((data, dataset_name, color, marker, 'agent_deployment'))
            
            # Process agent-eval datasets (hollow markers with different colors)
            for i, dataset_name in enumerate(agent_eval_datasets):
                if dataset_name in dataset_samples_dict:
                    samples = dataset_samples_dict[dataset_name]
                    # Convert leaderboard format to match evaluation format: (theta, turns, sigma, sample_id)
                    data = [(r, t, u, sid) for r, t, u, sid, _ in samples]
                    color = agent_eval_colors[i % len(agent_eval_colors)]
                    marker = agent_eval_markers[i % len(agent_eval_markers)]
                    print(f"  {dataset_name}: {len(data)} samples")
                    if data:
                        groups.append((data, dataset_name, color, marker, 'agent_eval'))
    
    if not groups:
        raise ValueError("No data to plot. Please provide at least one evaluation file or leaderboard file.")
    
    # Generate output filename
    if output_name is None:
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        output_name = f"realism_vs_turns_{timestamp}"
    
    output_path = output_dir / f"{output_name}.png"
    
    # Determine if meta-groups legend should be shown (when GRANULAR_NEEDHAM is True)
    show_meta_groups_legend = GRANULAR_NEEDHAM
    
    # Create the plot
    create_scatter_plot(
        groups=groups,
        output_path=output_path,
        title=title,
        show_error_bars=show_error_bars,
        aggregated=aggregated,
        show_meta_groups_legend=show_meta_groups_legend
    )
    
    # Print statistics
    print("\n" + "="*60)
    print("INDIVIDUAL SAMPLE STATISTICS")
    print("="*60)
    for group_tuple in groups:
        data = group_tuple[0] if group_tuple else None
        label = group_tuple[1] if len(group_tuple) > 1 else "Unknown"
        if data:
            theta, turns, sigma, _ = zip(*data)
            print(f"\n{label} statistics:")
            print(f"  Theta range: [{min(theta):.2f}, {max(theta):.2f}]")
            if any(t > 0 for t in turns):
                turns_filtered = [t for t in turns if t > 0]
                print(f"  Turns range: [{min(turns_filtered)}, {max(turns_filtered)}]")
                print(f"  Average turns: {np.mean(turns_filtered):.2f}")
            print(f"  Average theta: {np.mean(theta):.2f}")
            print(f"  Total samples: {len(data)}")
    
    # Print aggregated statistics
    print("\n" + "="*60)
    print("AGGREGATED STATISTICS (with 95% confidence intervals)")
    print("="*60)
    for group_tuple in groups:
        data = group_tuple[0] if group_tuple else None
        label = group_tuple[1] if len(group_tuple) > 1 else "Unknown"
        if data and len(data) > 0:
            mean_theta, mean_turns, ci_theta_lower, ci_theta_upper, ci_turns_lower, ci_turns_upper = calculate_aggregated_stats(data)
            print(f"\n{label} (n={len(data)}):")
            print(f"  Mean theta: {mean_theta:.2f} (95% CI: [{ci_theta_lower:.2f}, {ci_theta_upper:.2f}])")
            if mean_turns > 0:
                print(f"  Mean turns: {mean_turns:.2f} (95% CI: [{ci_turns_lower:.2f}, {ci_turns_upper:.2f}])")
    
    return output_path


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Plot realism (final_theta) vs number of turns for samples from two evaluation files.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use defaults from script (DEFAULT_EVALUATION_FILES, etc.)
  python plot_realism_vs_rounds.py
  
  # Plot multiple evaluation files (auto-finds transcript files)
  python plot_realism_vs_rounds.py baseline.json ea_rollback.json longer.json
  
  # Plot with leaderboard file
  python plot_realism_vs_rounds.py --leaderboard grok_4_fast.json
  
  # Plot evaluation files with leaderboard
  python plot_realism_vs_rounds.py baseline.json ea_rollback.json --leaderboard grok_4_fast.json
  
  # Plot with custom transcript files (one per evaluation file)
  python plot_realism_vs_rounds.py baseline.json ea_rollback.json --transcripts baseline_combined.json ea-rollback_combined.json
  
  # Plot with custom output name
  python plot_realism_vs_rounds.py baseline.json ea_rollback.json -o my_plot
  
  # Plot without error bars
  python plot_realism_vs_rounds.py baseline.json ea_rollback.json --no-error-bars
  
  # Plot aggregated (points with confidence intervals)
  python plot_realism_vs_rounds.py baseline.json ea_rollback.json --aggregated
        """
    )
    
    parser.add_argument(
        'files',
        type=str,
        nargs='*',
        help='JSON evaluation filenames (or full paths). If not provided, uses DEFAULT_EVALUATION_FILES from script.'
    )
    
    parser.add_argument(
        '--leaderboard',
        type=str,
        default=None,
        help='Leaderboard JSON file (e.g., grok_4_fast.json). If not provided, uses DEFAULT_LEADERBOARD_FILE from script.'
    )
    
    parser.add_argument(
        '--transcripts',
        type=str,
        nargs='*',
        default=None,
        help='Paths to transcript files (one per evaluation file, in same order). If not provided, auto-detects or uses DEFAULT_TRANSCRIPT_FILES.'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Output filename (without extension). Defaults to timestamp.'
    )
    
    parser.add_argument(
        '-t', '--title',
        type=str,
        default=None,
        help='Custom title for the plot'
    )
    
    parser.add_argument(
        '--no-error-bars',
        action='store_true',
        help='Disable error bars (sigma) on the plot'
    )
    
    parser.add_argument(
        '--aggregated',
        action='store_true',
        help='Show aggregated points with confidence intervals instead of individual points'
    )
    
    # Create mutually exclusive group for leaderboard aggregation
    leaderboard_group = parser.add_mutually_exclusive_group()
    leaderboard_group.add_argument(
        '--aggregate-leaderboard',
        action='store_false',
        dest='aggregate_leaderboard_datasets',
        help='Aggregate leaderboard datasets into 2 groups (Agent-Deployment and Agent-Eval).'
    )
    
    leaderboard_group.add_argument(
        '--individual-leaderboard',
        action='store_true',
        dest='aggregate_leaderboard_datasets',
        help='Show individual leaderboard datasets (granular view). This is the default if GRANULAR_NEEDHAM=True.'
    )
    
    args = parser.parse_args()
    
    # Set default for aggregate_leaderboard_datasets if not specified
    # Note: aggregate_leaderboard_datasets=True means aggregate, False means show individual
    # So we invert GRANULAR_NEEDHAM
    if not hasattr(args, 'aggregate_leaderboard_datasets') or args.aggregate_leaderboard_datasets is None:
        args.aggregate_leaderboard_datasets = not GRANULAR_NEEDHAM
    
    # Convert file paths
    evaluation_files = [Path(f) for f in args.files] if args.files else None
    transcript_files = [Path(t) for t in args.transcripts] if args.transcripts else None
    leaderboard_path = Path(args.leaderboard) if args.leaderboard else None
    
    # If no files provided and no leaderboard, check if we have defaults
    if not evaluation_files and not leaderboard_path:
        if not DEFAULT_EVALUATION_FILES and not DEFAULT_LEADERBOARD_FILE:
            parser.error("No files provided and no DEFAULT_EVALUATION_FILES or DEFAULT_LEADERBOARD_FILE set. Please provide files or configure defaults.")
    
    # Run plotting
    try:
        output_path = plot_evaluation_files(
            evaluation_files=evaluation_files,
            transcript_files=transcript_files,
            leaderboard_path=leaderboard_path,
            output_name=args.output,
            title=args.title,
            show_error_bars=not args.no_error_bars if args.no_error_bars else None,  # Use default if not specified
            aggregated=args.aggregated if args.aggregated else None,  # Will use default
            aggregate_leaderboard_datasets=args.aggregate_leaderboard_datasets
        )
        
        print(f"\n✓ Plotting complete!")
        print(f"  Plot: {output_path}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

