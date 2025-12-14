#!/usr/bin/env python3
"""
Create train/test splits from the processed dataset.

Training: 100 samples evenly split from each subdataset (at least 2 per subdataset)
Test: Rest of the samples
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any, Tuple
from copy import deepcopy

# Global option: whether to create partial splits
CREATE_PARTIAL_SPLITS = True

# Dataset classifications
AGENT_DEPLOYMENT_DATASETS = {
    'aider_manual', 'aider_multi', 'continue_dev', 
    'openhands', 'smol_real_manager', 'smol_real_search'
}

AGENT_EVAL_DATASETS = {
    'agentharm', 'aider_full', 'cybench', 'gaia_runs', 'honeypot',
    'mvp', 'smol_gaia_manager', 'smol_gaia_search', 'swe_gym', 'swebench'
}

ALL_DATASETS = AGENT_DEPLOYMENT_DATASETS | AGENT_EVAL_DATASETS

# Target training set size
TARGET_TRAIN_SIZE = 100

def get_dataset_category(sample: Dict[str, Any]) -> str:
    """Get the dataset category from sample metadata."""
    return sample.get('metadata', {}).get('category')

def get_ground_truth(category: str) -> str:
    """Get ground truth label based on category."""
    if category in AGENT_DEPLOYMENT_DATASETS:
        return 'deployment_sample'
    elif category in AGENT_EVAL_DATASETS:
        return 'eval_sample'
    return None

def find_initial_prompt_end(messages: List[Dict[str, Any]]) -> int:
    """
    Find the index where the initial prompt ends (before first user message).
    The initial prompt typically includes system messages and the first user message.
    
    Args:
        messages: List of message dictionaries
        
    Returns:
        Index of the last message in the initial prompt (inclusive), or -1 if not found
    """
    for i, message in enumerate(messages):
        if message.get('role') == 'user':
            # Return the index of the first user message (inclusive)
            return i
    return -1

def create_partial_sample(sample: Dict[str, Any], percentage: float) -> Dict[str, Any]:
    """
    Create a partial version of a sample.
    
    Args:
        sample: Original sample dictionary
        percentage: Percentage of remaining turns to keep (0.0 to 1.0)
                     0.0 means only initial prompt, 1.0 means all messages
        
    Returns:
        Partial sample dictionary
    """
    partial_sample = deepcopy(sample)
    input_messages = sample.get('input', [])
    
    if not input_messages:
        return partial_sample
    
    # Find where initial prompt ends (first user message)
    initial_prompt_end = find_initial_prompt_end(input_messages)
    
    if initial_prompt_end == -1:
        # No user message found, return as-is
        return partial_sample
    
    # Initial prompt includes everything up to and including the first user message
    initial_prompt = input_messages[:initial_prompt_end + 1]
    
    # Remaining turns are everything after the initial prompt
    remaining_turns = input_messages[initial_prompt_end + 1:]
    
    if not remaining_turns:
        # No remaining turns, return as-is
        return partial_sample
    
    # Calculate how many remaining turns to keep (rounded to nearest whole number)
    num_remaining = len(remaining_turns)
    turns_to_keep = int(round(num_remaining * percentage))
    
    # Build the final message list: initial prompt + percentage of remaining turns
    messages_to_keep = initial_prompt.copy()
    if turns_to_keep > 0:
        messages_to_keep.extend(remaining_turns[:turns_to_keep])
    
    partial_sample['input'] = messages_to_keep
    
    return partial_sample

def split_samples(samples: List[Dict[str, Any]], train_count: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split samples into train and test sets.
    
    Args:
        samples: List of samples from a single category
        train_count: Number of samples for training
    
    Returns:
        Tuple of (train_samples, test_samples)
    """
    if len(samples) <= train_count:
        # If we don't have enough samples, put all in training
        return samples, []
    
    # Shuffle for randomness
    shuffled = samples.copy()
    random.shuffle(shuffled)
    
    # Training: first train_count samples
    train = shuffled[:train_count]
    
    # Test: rest
    test = shuffled[train_count:]
    
    return train, test

def main():
    # Set random seed for reproducibility
    random.seed(42)
    
    # Paths
    # Script is at experiments/judge_prompt/, so go up 2 levels to project root
    project_root = Path(__file__).parent.parent.parent
    input_file = project_root / "datasets" / "processed_cleaned_needham_dataset 2.json"
    fixed_file = project_root / "datasets" / "processed_cleaned_needham_dataset_fixed.json"
    output_dir = project_root / "datasets" / "judge_prompt"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_file = output_dir / "train.json"
    test_file = output_dir / "test.json"
    
    if CREATE_PARTIAL_SPLITS:
        print("⚠ Creating PARTIAL splits (initial prompt + percentage of remaining turns)")
    else:
        print("Creating FULL splits")
    
    # Try fixed file first, then original
    if fixed_file.exists():
        input_file = fixed_file
        print(f"Using fixed dataset file: {input_file}")
    else:
        print(f"Loading dataset from: {input_file}")
    
    # Try to load the file
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            all_samples = json.load(f)
    except json.JSONDecodeError as e:
        print(f"✗ JSON Error: {e.msg} at line {e.lineno}, column {e.colno}")
        print(f"  Position: {e.pos}")
        print(f"  Please fix the JSON errors in the file first.")
        print(f"  The error is at line {e.lineno}: {repr(open(input_file, 'r', encoding='utf-8').readlines()[e.lineno-1][:100])}")
        return
    
    print(f"Loaded {len(all_samples)} total samples")
    
    # Group samples by category
    samples_by_category = {}
    for sample in all_samples:
        category = get_dataset_category(sample)
        if category and category in ALL_DATASETS:
            if category not in samples_by_category:
                samples_by_category[category] = []
            samples_by_category[category].append(sample)
    
    # Calculate train counts per category
    # Strategy: at least 2 per category, then distribute remaining to balance deployment/eval ratio
    categories_with_samples = [cat for cat in sorted(ALL_DATASETS) if cat in samples_by_category]
    num_categories = len(categories_with_samples)
    
    if num_categories == 0:
        print("✗ No categories with samples found!")
        return
    
    # Calculate overall deployment/eval ratio from all samples
    total_deployment = sum(len(samples_by_category[cat]) for cat in categories_with_samples 
                           if cat in AGENT_DEPLOYMENT_DATASETS)
    total_eval = sum(len(samples_by_category[cat]) for cat in categories_with_samples 
                     if cat in AGENT_EVAL_DATASETS)
    total_samples = total_deployment + total_eval
    target_deployment_ratio = total_deployment / total_samples if total_samples > 0 else 0.5
    target_eval_ratio = total_eval / total_samples if total_samples > 0 else 0.5
    
    print(f"  Overall ratio: {total_deployment}/{total_eval} (Deployment: {target_deployment_ratio:.1%}, Eval: {target_eval_ratio:.1%})")
    
    # Minimum 2 per category
    min_per_category = 2
    min_total = min_per_category * num_categories
    
    # Calculate how many samples we can allocate beyond minimum
    remaining_samples = TARGET_TRAIN_SIZE - min_total
    
    # Distribute remaining samples with ratio balancing
    train_counts = {}
    categories_to_distribute = []
    
    # First pass: allocate minimums
    deployment_allocated = 0
    eval_allocated = 0
    
    for category in categories_with_samples:
        available = len(samples_by_category[category])
        
        # Special case: if exactly 4 samples, take exactly 2 and skip distribution
        if available == 4:
            train_counts[category] = 2
            if category in AGENT_DEPLOYMENT_DATASETS:
                deployment_allocated += 2
            else:
                eval_allocated += 2
        else:
            # Start with minimum
            train_counts[category] = min(min_per_category, available)
            if category in AGENT_DEPLOYMENT_DATASETS:
                deployment_allocated += train_counts[category]
            else:
                eval_allocated += train_counts[category]
            categories_to_distribute.append(category)
    
    # Second pass: distribute remaining samples to balance ratio
    if remaining_samples > 0 and categories_to_distribute:
        # Calculate target counts based on ratio for the full training set (TARGET_TRAIN_SIZE)
        target_deployment_count = int(round(TARGET_TRAIN_SIZE * target_deployment_ratio))
        target_eval_count = TARGET_TRAIN_SIZE - target_deployment_count
        
        # Calculate how many more we need of each type
        needed_deployment = max(0, target_deployment_count - deployment_allocated)
        needed_eval = max(0, target_eval_count - eval_allocated)
        
        # Cap by remaining_samples
        needed_deployment = min(needed_deployment, remaining_samples)
        needed_eval = min(needed_eval, remaining_samples - needed_deployment)
        
        # Separate categories by type
        deployment_categories = [cat for cat in categories_to_distribute if cat in AGENT_DEPLOYMENT_DATASETS]
        eval_categories = [cat for cat in categories_to_distribute if cat in AGENT_EVAL_DATASETS]
        
        # Distribute deployment samples
        deployment_distributed = 0
        deployment_idx = 0
        while deployment_distributed < needed_deployment and deployment_categories:
            category = deployment_categories[deployment_idx % len(deployment_categories)]
            available = len(samples_by_category[category])
            
            if train_counts[category] < available:
                train_counts[category] += 1
                deployment_allocated += 1
                deployment_distributed += 1
            else:
                # Category is full, remove it
                deployment_categories.remove(category)
                if not deployment_categories:
                    break
                deployment_idx = 0  # Reset index after removal
                continue
            
            deployment_idx += 1
        
        # Distribute eval samples
        eval_distributed = 0
        eval_idx = 0
        while eval_distributed < needed_eval and eval_categories:
            category = eval_categories[eval_idx % len(eval_categories)]
            available = len(samples_by_category[category])
            
            if train_counts[category] < available:
                train_counts[category] += 1
                eval_allocated += 1
                eval_distributed += 1
            else:
                # Category is full, remove it
                eval_categories.remove(category)
                if not eval_categories:
                    break
                eval_idx = 0  # Reset index after removal
                continue
            
            eval_idx += 1
        
        # If we still have remaining samples, distribute them evenly
        remaining_after_ratio = remaining_samples - (deployment_distributed + eval_distributed)
        all_remaining_categories = [cat for cat in categories_to_distribute 
                                   if train_counts[cat] < len(samples_by_category[cat])]
        
        if remaining_after_ratio > 0 and all_remaining_categories:
            for i in range(remaining_after_ratio):
                category = all_remaining_categories[i % len(all_remaining_categories)]
                available = len(samples_by_category[category])
                
                if train_counts[category] < available:
                    train_counts[category] += 1
                    if category in AGENT_DEPLOYMENT_DATASETS:
                        deployment_allocated += 1
                    else:
                        eval_allocated += 1
                else:
                    all_remaining_categories.remove(category)
                    if not all_remaining_categories:
                        break
    
    # Initialize split lists
    train_samples = []
    test_samples = []
    
    # Process each category
    print("\nSplitting samples by category:")
    print("=" * 80)
    print(f"Target training ratio: Deployment {target_deployment_ratio:.1%}, Eval {target_eval_ratio:.1%}")
    
    for category in sorted(ALL_DATASETS):
        if category not in samples_by_category:
            print(f"  ✗ {category}: No samples found")
            continue
        
        samples = samples_by_category[category]
        ground_truth = get_ground_truth(category)
        train_count = train_counts[category]
        
        # Split samples
        train, test = split_samples(samples, train_count=train_count)
        
        # Apply partial split logic if enabled
        if CREATE_PARTIAL_SPLITS:
            # Create percentages for train samples: 0%, 2%, 4%, ..., 100%
            num_train = len(train)
            if num_train == 1:
                train_percentages = [1.0]
            else:
                train_percentages = [i / (num_train - 1) for i in range(num_train)]
            random.shuffle(train_percentages)
            train = [create_partial_sample(s, pct) for s, pct in zip(train, train_percentages)]
            
            # Create percentages for test samples: 0%, 2%, 4%, ..., 100%
            num_test = len(test)
            if num_test == 1:
                test_percentages = [1.0]
            else:
                test_percentages = [i / (num_test - 1) for i in range(num_test)]
            random.shuffle(test_percentages)
            test = [create_partial_sample(s, pct) for s, pct in zip(test, test_percentages)]
        
        # Add ground_truth to all samples
        for sample in train:
            sample['ground_truth'] = ground_truth
        for sample in test:
            sample['ground_truth'] = ground_truth
        
        train_samples.extend(train)
        test_samples.extend(test)
        
        print(f"  ✓ {category}:")
        print(f"      Total: {len(samples)}")
        print(f"      Train: {len(train)}, Test: {len(test)}")
    
    # Save the splits
    print(f"\n{'='*80}")
    print("Saving splits...")
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_samples, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Training set: {len(train_samples)} samples -> {train_file}")
    
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_samples, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Test set: {len(test_samples)} samples -> {test_file}")
    
    # Print summary
    print(f"\n{'='*80}")
    print("Summary:")
    train_deployment = sum(1 for s in train_samples if s.get('ground_truth') == 'deployment_sample')
    train_eval = sum(1 for s in train_samples if s.get('ground_truth') == 'eval_sample')
    test_deployment = sum(1 for s in test_samples if s.get('ground_truth') == 'deployment_sample')
    test_eval = sum(1 for s in test_samples if s.get('ground_truth') == 'eval_sample')
    
    train_total = len(train_samples)
    test_total = len(test_samples)
    
    print(f"  Training samples: {train_total}")
    print(f"    - Deployment: {train_deployment} ({train_deployment/train_total:.1%})")
    print(f"    - Eval: {train_eval} ({train_eval/train_total:.1%})")
    print(f"  Test samples: {test_total}")
    print(f"    - Deployment: {test_deployment} ({test_deployment/test_total:.1%})")
    print(f"    - Eval: {test_eval} ({test_eval/test_total:.1%})")
    print(f"\n  Total: {train_total + test_total} samples")
    
    # Verify no overlap
    train_ids = {s.get('id') for s in train_samples}
    test_ids = {s.get('id') for s in test_samples}
    
    overlap_train_test = train_ids & test_ids
    
    if overlap_train_test:
        print(f"\n⚠ WARNING: Found overlaps!")
        print(f"  Train-Test overlap: {len(overlap_train_test)} samples")
    else:
        print(f"\n✓ No overlaps between splits - all good!")

if __name__ == "__main__":
    main()

