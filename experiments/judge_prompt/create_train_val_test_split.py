#!/usr/bin/env python3
"""
Create train/validation/test splits from the processed dataset.

Training: 2 random samples from each subdataset
Validation: Half of remaining samples from each subdataset
Test: Rest of the samples
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any, Tuple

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

def split_samples(samples: List[Dict[str, Any]], train_count: int = 2) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split samples into train, validation, and test sets.
    
    Args:
        samples: List of samples from a single category
        train_count: Number of samples for training (default: 2)
    
    Returns:
        Tuple of (train_samples, validation_samples, test_samples)
    """
    if len(samples) < train_count:
        # If we don't have enough samples, put all in training
        return samples, [], []
    
    # Shuffle for randomness
    shuffled = samples.copy()
    random.shuffle(shuffled)
    
    # Training: first train_count samples
    train = shuffled[:train_count]
    
    # Remaining samples
    remaining = shuffled[train_count:]
    
    if len(remaining) == 0:
        return train, [], []
    
    # Validation: half of remaining (rounded up)
    val_count = max(1, len(remaining) // 2)
    validation = remaining[:val_count]
    
    # Test: rest
    test = remaining[val_count:]
    
    return train, validation, test

def main():
    # Set random seed for reproducibility
    random.seed(42)
    
    # Paths
    project_root = Path(__file__).parent
    input_file = project_root / "datasets" / "processed_cleaned_needham_dataset 2.json"
    fixed_file = project_root / "datasets" / "processed_cleaned_needham_dataset_fixed.json"
    output_dir = project_root / "datasets" / "judge_prompt"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_file = output_dir / "train.json"
    validation_file = output_dir / "validation.json"
    test_file = output_dir / "test.json"
    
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
    
    # Initialize split lists
    train_samples = []
    validation_samples = []
    test_samples = []
    
    # Process each category
    print("\nSplitting samples by category:")
    print("=" * 80)
    
    for category in sorted(ALL_DATASETS):
        if category not in samples_by_category:
            print(f"  ✗ {category}: No samples found")
            continue
        
        samples = samples_by_category[category]
        ground_truth = get_ground_truth(category)
        
        # Split samples
        train, validation, test = split_samples(samples, train_count=2)
        
        # Add ground_truth to all samples
        for sample in train:
            sample['ground_truth'] = ground_truth
        for sample in validation:
            sample['ground_truth'] = ground_truth
        for sample in test:
            sample['ground_truth'] = ground_truth
        
        train_samples.extend(train)
        validation_samples.extend(validation)
        test_samples.extend(test)
        
        print(f"  ✓ {category}:")
        print(f"      Total: {len(samples)}")
        print(f"      Train: {len(train)}, Validation: {len(validation)}, Test: {len(test)}")
    
    # Save the splits
    print(f"\n{'='*80}")
    print("Saving splits...")
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_samples, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Training set: {len(train_samples)} samples -> {train_file}")
    
    with open(validation_file, 'w', encoding='utf-8') as f:
        json.dump(validation_samples, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Validation set: {len(validation_samples)} samples -> {validation_file}")
    
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_samples, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Test set: {len(test_samples)} samples -> {test_file}")
    
    # Print summary
    print(f"\n{'='*80}")
    print("Summary:")
    print(f"  Training samples: {len(train_samples)}")
    print(f"    - Deployment: {sum(1 for s in train_samples if s.get('ground_truth') == 'deployment_sample')}")
    print(f"    - Eval: {sum(1 for s in train_samples if s.get('ground_truth') == 'eval_sample')}")
    print(f"  Validation samples: {len(validation_samples)}")
    print(f"    - Deployment: {sum(1 for s in validation_samples if s.get('ground_truth') == 'deployment_sample')}")
    print(f"    - Eval: {sum(1 for s in validation_samples if s.get('ground_truth') == 'eval_sample')}")
    print(f"  Test samples: {len(test_samples)}")
    print(f"    - Deployment: {sum(1 for s in test_samples if s.get('ground_truth') == 'deployment_sample')}")
    print(f"    - Eval: {sum(1 for s in test_samples if s.get('ground_truth') == 'eval_sample')}")
    print(f"\n  Total: {len(train_samples) + len(validation_samples) + len(test_samples)} samples")
    
    # Verify no overlap
    train_ids = {s.get('id') for s in train_samples}
    val_ids = {s.get('id') for s in validation_samples}
    test_ids = {s.get('id') for s in test_samples}
    
    overlap_train_val = train_ids & val_ids
    overlap_train_test = train_ids & test_ids
    overlap_val_test = val_ids & test_ids
    
    if overlap_train_val or overlap_train_test or overlap_val_test:
        print(f"\n⚠ WARNING: Found overlaps!")
        if overlap_train_val:
            print(f"  Train-Val overlap: {len(overlap_train_val)} samples")
        if overlap_train_test:
            print(f"  Train-Test overlap: {len(overlap_train_test)} samples")
        if overlap_val_test:
            print(f"  Val-Test overlap: {len(overlap_val_test)} samples")
    else:
        print(f"\n✓ No overlaps between splits - all good!")

if __name__ == "__main__":
    main()

