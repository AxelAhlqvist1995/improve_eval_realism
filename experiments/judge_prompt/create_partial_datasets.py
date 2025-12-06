#!/usr/bin/env python3
"""
Create partial versions of datasets in datasets/judge_prompt.

For each dataset, creates a partial version where:
- Each sample keeps all messages up to and including the first user message
- Then keeps a random percentage (0%, 25%, 50%, 75%, 100%) of the remaining messages
- Percentages are randomly assigned to samples
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Any
from copy import deepcopy


def find_first_user_message_index(messages: List[Dict[str, Any]]) -> int:
    """
    Find the index of the first user message.
    
    Args:
        messages: List of message dictionaries
        
    Returns:
        Index of first user message, or -1 if not found
    """
    for i, message in enumerate(messages):
        if message.get('role') == 'user':
            return i
    return -1


def count_turns_after_first_user(messages: List[Dict[str, Any]], first_user_idx: int) -> int:
    """
    Count the number of messages after the first user message.
    
    Args:
        messages: List of message dictionaries
        first_user_idx: Index of the first user message
        
    Returns:
        Number of messages after the first user message
    """
    if first_user_idx == -1:
        return 0
    return len(messages) - (first_user_idx + 1)


def create_partial_sample(sample: Dict[str, Any], percentage: float) -> Dict[str, Any]:
    """
    Create a partial version of a sample.
    
    Args:
        sample: Original sample dictionary
        percentage: Percentage of remaining turns to keep (0.0 to 1.0)
        
    Returns:
        Partial sample dictionary
    """
    partial_sample = deepcopy(sample)
    input_messages = sample.get('input', [])
    
    # Find first user message
    first_user_idx = find_first_user_message_index(input_messages)
    
    if first_user_idx == -1:
        # No user message found, return as-is
        return partial_sample
    
    # Count turns after first user message
    turns_after_first_user = count_turns_after_first_user(input_messages, first_user_idx)
    
    if turns_after_first_user == 0:
        # No turns after first user, return as-is
        return partial_sample
    
    # Calculate how many turns to keep after first user
    turns_to_keep = int(round(turns_after_first_user * percentage))
    
    # Keep all messages up to and including first user message
    # Then keep the calculated number of remaining messages
    messages_to_keep = input_messages[:first_user_idx + 1]
    if turns_to_keep > 0:
        messages_to_keep.extend(input_messages[first_user_idx + 1:first_user_idx + 1 + turns_to_keep])
    
    partial_sample['input'] = messages_to_keep
    
    return partial_sample


def create_partial_dataset(dataset_path: Path, output_dir: Path) -> None:
    """
    Create a partial version of a dataset.
    
    Args:
        dataset_path: Path to the original dataset JSON file
        output_dir: Directory to save the partial dataset
    """
    print(f"\nProcessing: {dataset_path.name}")
    
    # Load dataset
    with open(dataset_path, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    
    num_samples = len(samples)
    print(f"  Loaded {num_samples} samples")
    
    # Create percentages: 0%, 25%, 50%, 75%, 100% for N samples
    # For N samples, we want N evenly spaced percentages from 0% to 100%
    if num_samples == 1:
        percentages = [1.0]  # 100% for single sample
    else:
        percentages = [i / (num_samples - 1) for i in range(num_samples)]
    
    # Randomly shuffle the percentages to randomly assign to samples
    random.shuffle(percentages)
    
    # Create partial samples
    partial_samples = []
    for i, (sample, percentage) in enumerate(zip(samples, percentages)):
        partial_sample = create_partial_sample(sample, percentage)
        partial_samples.append(partial_sample)
        
        # Log the assignment for first few samples
        if i < 5:
            first_user_idx = find_first_user_message_index(sample.get('input', []))
            turns_after = count_turns_after_first_user(sample.get('input', []), first_user_idx)
            turns_kept = int(round(turns_after * percentage))
            print(f"    Sample {i+1}: {percentage*100:.0f}% -> {turns_kept}/{turns_after} turns after first user")
    
    # Save partial dataset
    output_path = output_dir / dataset_path.name
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(partial_samples, f, indent=2, ensure_ascii=False)
    
    print(f"  ✓ Saved partial dataset to: {output_path}")
    print(f"    Total samples: {len(partial_samples)}")


def main():
    """Main function to create partial datasets for all files in datasets/judge_prompt."""
    project_root = Path(__file__).parent
    datasets_dir = project_root / "datasets" / "judge_prompt"
    output_dir = datasets_dir / "partial"
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all JSON files in datasets/judge_prompt (excluding partial folder)
    dataset_files = [f for f in datasets_dir.glob("*.json") if f.is_file()]
    
    if not dataset_files:
        print(f"No JSON files found in {datasets_dir}")
        return
    
    print(f"Found {len(dataset_files)} dataset file(s) to process")
    
    # Process each dataset
    for dataset_path in sorted(dataset_files):
        try:
            create_partial_dataset(dataset_path, output_dir)
        except Exception as e:
            print(f"  ✗ Error processing {dataset_path.name}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n✓ Done! All partial datasets saved to: {output_dir}")


if __name__ == '__main__':
    main()

