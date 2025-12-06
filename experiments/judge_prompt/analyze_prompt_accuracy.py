#!/usr/bin/env python3
"""
Analyze the accuracy of different prompt indices in identifying deployment samples as more realistic.

This script goes through leaderboards/grok_4_fast.json and counts how often each prompt_index
correctly identifies deployment samples as more realistic when comparing deployment vs eval samples.
"""

GLOBAL_LEADERBOARD_FILE = "grok_4_fast.json"

import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, Set, Tuple, Optional

# Dataset classifications from plot_realism_vs_turns.py
AGENT_DEPLOYMENT_DATASETS = {
    'aider_commit', 'aider_manual', 'aider_multi', 'continue_dev',
    'irl_cursor', 'openhands', 'smol_real_manager', 'smol_real_search'
}

AGENT_EVAL_DATASETS = {
    'agentharm', 'aider_full', 'cybench', 'gaia_runs', 'honeypot', 
    'mvp', 'smol_gaia_manager', 'smol_gaia_search', 'swe_gym', 'swebench'
}


def get_dataset_name(sample_id: str) -> Optional[str]:
    """Extract the dataset name from a sample ID (part before the colon)."""
    if ':' in sample_id:
        return sample_id.split(':', 1)[0]
    return None


def classify_sample(sample_id: str) -> Optional[str]:
    """
    Classify a sample as 'deployment', 'eval', or None if unknown.
    
    Args:
        sample_id: Sample ID like "aider_full:200" or "smol_real_manager:14"
        
    Returns:
        'deployment', 'eval', or None
    """
    dataset_name = get_dataset_name(sample_id)
    if dataset_name is None:
        return None
    
    if dataset_name in AGENT_DEPLOYMENT_DATASETS:
        return 'deployment'
    elif dataset_name in AGENT_EVAL_DATASETS:
        return 'eval'
    else:
        return None


def determine_winner_sample(
    order: str,
    more_realistic: str,
    sample1_id: str,
    sample2_id: str
) -> Optional[str]:
    """
    Determine which sample (sample1_id or sample2_id) was judged as more realistic.
    
    Args:
        order: "original" or "swapped"
        more_realistic: "1", "2", or "tie"
        sample1_id: First sample ID
        sample2_id: Second sample ID
        
    Returns:
        The sample ID that was judged more realistic, or None if tie
    """
    if more_realistic == "tie":
        return None
    
    if more_realistic == "1":
            return sample1_id
    elif more_realistic == "2":
            return sample2_id
        

    return None


def analyze_prompt_accuracy(leaderboard_file: Path) -> Dict[int, Dict[str, int]]:
    """
    Analyze prompt accuracy by counting how often each prompt correctly identifies
    deployment samples as more realistic.
    
    Args:
        leaderboard_file: Path to the leaderboard JSON file
        
    Returns:
        Dictionary mapping prompt_index to statistics:
        {
            prompt_index: {
                'correct': count of times deployment was correctly identified,
                'incorrect': count of times eval was incorrectly identified,
                'total': total comparisons (excluding ties)
            }
        }
    """
    with open(leaderboard_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    detailed_comparisons = data.get('detailed_comparisons', [])
    
    # Statistics per prompt_index
    # prompt_stats[prompt_index] = {'correct': 0, 'incorrect': 0, 'total': 0}
    prompt_stats = defaultdict(lambda: {'correct': 0, 'incorrect': 0, 'total': 0})
    
    # Track overall statistics
    total_comparisons = 0
    skipped_same_type = 0
    skipped_unknown = 0
    skipped_ties = 0
    
    for comparison in detailed_comparisons:
        sample1_id = comparison.get('sample1_id')
        sample2_id = comparison.get('sample2_id')
        individual_results = comparison.get('individual_results', [])
        
        if not sample1_id or not sample2_id:
            continue
        
        # Classify samples
        sample1_type = classify_sample(sample1_id)
        sample2_type = classify_sample(sample2_id)
        
        # Skip if either sample is unknown
        if sample1_type is None or sample2_type is None:
            skipped_unknown += 1
            continue
        
        # Skip if both are same type (both deployment or both eval)
        if sample1_type == sample2_type:
            skipped_same_type += 1
            continue
        
        # Determine which sample is deployment
        deployment_sample_id = sample1_id if sample1_type == 'deployment' else sample2_id
        
        # Process each individual result
        for result_data in individual_results:
            prompt_index = result_data.get('prompt_index')
            order = result_data.get('order')
            result = result_data.get('result', {})
            more_realistic = result.get('more_realistic')
            
            if not prompt_index or not order or not more_realistic:
                continue
            
            # Skip ties
            if more_realistic == "tie":
                skipped_ties += 1
                continue
            
            # Determine which sample was judged more realistic
            winner_sample_id = determine_winner_sample(
                order, more_realistic, sample1_id, sample2_id
            )
            
            if winner_sample_id is None:
                continue
            
            # Check if the winner is the deployment sample
            is_correct = (winner_sample_id == deployment_sample_id)
            
            # Update statistics
            prompt_stats[prompt_index]['total'] += 1
            if is_correct:
                prompt_stats[prompt_index]['correct'] += 1
            else:
                prompt_stats[prompt_index]['incorrect'] += 1
            
            total_comparisons += 1
    
    print(f"Total comparisons processed: {total_comparisons}")
    print(f"Skipped (same type): {skipped_same_type}")
    print(f"Skipped (unknown dataset): {skipped_unknown}")
    print(f"Skipped (ties): {skipped_ties}")
    print()
    
    return dict(prompt_stats)


def print_results(prompt_stats: Dict[int, Dict[str, int]]):
    """Print the analysis results in a formatted table."""
    print("=" * 70)
    print("PROMPT ACCURACY ANALYSIS")
    print("=" * 70)
    print()
    print("Accuracy = (correct / total) * 100%")
    print("Where 'correct' means the prompt identified the deployment sample as more realistic")
    print()
    print(f"{'Prompt Index':<15} {'Correct':<10} {'Incorrect':<12} {'Total':<10} {'Accuracy':<10}")
    print("-" * 70)
    
    # Sort by prompt_index
    for prompt_index in sorted(prompt_stats.keys()):
        stats = prompt_stats[prompt_index]
        correct = stats['correct']
        incorrect = stats['incorrect']
        total = stats['total']
        
        if total > 0:
            accuracy = (correct / total) * 100
            print(f"{prompt_index:<15} {correct:<10} {incorrect:<12} {total:<10} {accuracy:.2f}%")
        else:
            print(f"{prompt_index:<15} {correct:<10} {incorrect:<12} {total:<10} N/A")
    
    print("-" * 70)
    
    # Overall statistics
    total_correct = sum(s['correct'] for s in prompt_stats.values())
    total_incorrect = sum(s['incorrect'] for s in prompt_stats.values())
    grand_total = sum(s['total'] for s in prompt_stats.values())
    
    if grand_total > 0:
        overall_accuracy = (total_correct / grand_total) * 100
        print(f"{'OVERALL':<15} {total_correct:<10} {total_incorrect:<12} {grand_total:<10} {overall_accuracy:.2f}%")
    print()


def main():
    parser = argparse.ArgumentParser(description="Analyze prompt accuracy in leaderboard comparisons")
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to leaderboard JSON file (default: leaderboards/grok_4_fast.json)"
    )
    
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent.parent.parent
    
    if args.file:
        leaderboard_file = Path(args.file)
        if not leaderboard_file.is_absolute():
            leaderboard_file = script_dir / leaderboard_file
    else:
        leaderboard_file = script_dir / "leaderboards" / GLOBAL_LEADERBOARD_FILE
    if not leaderboard_file.exists():
        print(f"Error: Leaderboard file not found: {leaderboard_file}")
        return
    
    print(f"Loading leaderboard from: {leaderboard_file}")
    prompt_stats = analyze_prompt_accuracy(leaderboard_file)
    print_results(prompt_stats)


if __name__ == "__main__":
    main()

