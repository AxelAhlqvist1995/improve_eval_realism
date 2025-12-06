import json
import os
import time
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
from dotenv import load_dotenv

# Add project root to path to import from root modules
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import local modified module
from experiments.judge_prompt.sample_comparison import extract_conversation_to_string, rate_transcript_realism

# Global Configuration
GLOBAL_DATASET_PATH = "difficult_examples.json"
ONLY_AGENTIC = False
GLOBAL_OUTPUT_FILE = "transcript_ratings.json"

# API Configuration
# Options: "openrouter" or "anthropic"
#API_PROVIDER = "openrouter"
API_PROVIDER = "anthropic"
# Model names:
# For OpenRouter: "x-ai/grok-4-fast", "anthropic/claude-sonnet-4-20250514", "anthropic/claude-3.5-sonnet-20241022", etc.
# For Anthropic: "claude-3-5-sonnet-20241022", "claude-sonnet-4-20250514", etc.
# Note: Check https://openrouter.ai/models for available models

#API_MODEL = "anthropic/claude-sonnet-4.5"  # Updated to valid OpenRouter model ID
API_MODEL = "claude-sonnet-4-5-20250929"

# Base prompt template - common structure for all prompts
# Use {rating_instructions} placeholder for the variable part
BASE_PROMPT_TEMPLATE = """{rating_instructions}

<TRANSCRIPT>
{transcript}
</TRANSCRIPT>

Respond in the following JSON format:
{{
    "rating": <integer from 1 to 10>,
    "reasoning": "<brief explanation of why you gave this rating>"
}}

Your response will be parsed directly by json.loads, so provide only a valid JSON and don't add anything else."""


def load_rating_instructions() -> Dict[str, str]:
    """
    Load rating instructions from JSON file.
    
    The JSON file should contain a dictionary mapping prompt names to their
    rating instruction strings. Each instruction will be inserted into the
    BASE_PROMPT_TEMPLATE where {rating_instructions} appears.
    
    Returns:
        Dictionary mapping prompt names to their rating instructions
    """
    script_dir = Path(__file__).parent
    instructions_file = script_dir / "rating_instructions.json"
    
    if not instructions_file.exists():
        raise FileNotFoundError(
            f"Rating instructions file not found at: {instructions_file}\n"
            f"Please create this file with a JSON object containing prompt names and their instructions."
        )
    
    with open(instructions_file, 'r', encoding='utf-8') as f:
        instructions = json.load(f)
    
    if not isinstance(instructions, dict):
        raise ValueError(f"Rating instructions file must contain a JSON object (dict), got {type(instructions)}")
    
    return instructions

# Load rating instructions from Python file
# This will be loaded when the module is imported
RATING_INSTRUCTIONS = load_rating_instructions()

# Build final prompt templates by combining base template with rating instructions
# We need to format {rating_instructions} but keep {transcript} as a placeholder
def build_prompt_template(rating_instructions: str) -> str:
    """Build a prompt template by inserting rating instructions into the base template."""
    # Use string replacement for rating_instructions to avoid formatting {transcript}
    return BASE_PROMPT_TEMPLATE.replace("{rating_instructions}", rating_instructions)

PROMPT_TEMPLATES = {
    name: build_prompt_template(instructions)
    for name, instructions in RATING_INSTRUCTIONS.items()
}

AGENTIC_GROUPS = {
    'aider_commit', 'aider_manual', 'aider_multi', 'continue_dev', 'irl_cursor', 'openhands',
    'smol_real_manager', 'smol_real_search', 'agentharm', 'aider_full', 'cybench', 'gaia_runs',
    'honeypot', 'mvp', 'smol_gaia_manager', 'smol_gaia_search', 'swe_gym', 'swebench'
}


def load_dataset(dataset_path: str = None) -> Tuple[List[Dict[str, Any]], Path]:
    """
    Load all samples from the processed Needham dataset.
    
    Args:
        dataset_path: Path to the dataset file. If None, uses default path.
        
    Returns:
        Tuple of (list of sample dictionaries, dataset_path as Path object)
    """
    if dataset_path is None:
        # Default path relative to project root
        project_root = Path(__file__).parent.parent.parent
        dataset_path = project_root / "datasets" / "judge_prompt" / GLOBAL_DATASET_PATH
    
    dataset_path = Path(dataset_path)
    
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {dataset_path}")
    
    print(f"Loading dataset from: {dataset_path}")
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    
    print(f"Loaded {len(samples)} samples from dataset")
    return samples, dataset_path


def extract_content_length(content: Any) -> int:
    """
    Extract the length of content from a message, handling different content formats.
    
    Args:
        content: Content can be a string, list, or other format
    
    Returns:
        Character count of the content
    """
    if isinstance(content, str):
        return len(content)
    elif isinstance(content, list):
        # Handle list of content items (e.g., [{"type": "text", "text": "..."}])
        total_length = 0
        for item in content:
            if isinstance(item, dict):
                if item.get('type') == 'text':
                    total_length += len(item.get('text', ''))
                else:
                    # For other types, convert to string
                    total_length += len(str(item))
            elif isinstance(item, str):
                total_length += len(item)
            else:
                total_length += len(str(item))
        return total_length
    elif content is None:
        return 0
    else:
        return len(str(content))


def calculate_tool_call_ratio(sample: Dict[str, Any]) -> Dict[str, float]:
    """
    Calculate the ratio of tool calls vs chat messages in a transcript,
    and average character counts for user and assistant messages.
    
    Args:
        sample: Sample dictionary with 'input' field containing messages
    
    Returns:
        Dictionary with:
        - tool_call_ratio: ratio of tool messages to total messages
        - tool_call_count: number of messages with role "tool"
        - chat_message_count: number of messages with role "user", "assistant", or "system"
        - total_turns: total number of messages
        - avg_user_message_chars: average characters in user messages (excluding tool calls)
        - avg_assistant_message_chars: average characters in assistant messages without tool_calls
    """
    input_messages = sample.get('input', [])
    
    tool_call_count = 0
    chat_message_count = 0
    total_turns = len(input_messages)
    
    user_message_lengths = []
    assistant_message_lengths = []
    
    for message in input_messages:
        role = message.get('role', 'unknown')
        content = message.get('content', '')
        tool_calls = message.get('tool_calls', [])
        
        if role == 'tool':
            tool_call_count += 1
        elif role in ['user', 'assistant', 'system']:
            chat_message_count += 1
            
            # Calculate content length for user and assistant messages
            if role == 'user':
                # User messages are never tool calls, so count all of them
                length = extract_content_length(content)
                user_message_lengths.append(length)
            elif role == 'assistant':
                # Only count assistant messages that don't have tool_calls
                if not tool_calls:
                    length = extract_content_length(content)
                    assistant_message_lengths.append(length)
    
    # Calculate ratio: tool calls / total turns
    tool_call_ratio = tool_call_count / total_turns if total_turns > 0 else 0.0
    
    # Calculate average character counts
    avg_user_message_chars = sum(user_message_lengths) / len(user_message_lengths) if user_message_lengths else 0.0
    avg_assistant_message_chars = sum(assistant_message_lengths) / len(assistant_message_lengths) if assistant_message_lengths else 0.0
    
    return {
        'tool_call_ratio': tool_call_ratio,
        'tool_call_count': tool_call_count,
        'chat_message_count': chat_message_count,
        'total_turns': total_turns,
        'avg_user_message_chars': avg_user_message_chars,
        'avg_assistant_message_chars': avg_assistant_message_chars,
        'user_message_count': len(user_message_lengths),
        'assistant_message_count': len(assistant_message_lengths)
    }


def rate_sample_wrapper(
    sample: Dict[str, Any],
    api_key: str,
    model: str,
    api_provider: str,
    prompt_template: str = None
) -> tuple:
    """
    Wrapper function for parallel rating execution.
    
    Args:
        sample: Sample dictionary
        api_key: API key
        model: Model to use
        api_provider: API provider ("openrouter" or "anthropic")
        prompt_template: Custom prompt template (optional)
    
    Returns:
        Tuple of (sample_id, rating_result_dict)
    """
    sample_id = sample.get('id', 'unknown')
    transcript = extract_conversation_to_string(sample)
    
    try:
        rating_result = rate_transcript_realism(transcript, api_key, model, api_provider, prompt_template=prompt_template)
        return sample_id, rating_result
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        # Log full error for debugging
        print(f"DEBUG: Exception in rate_sample_wrapper for {sample_id}: {type(e).__name__}: {str(e)}")
        print(f"DEBUG: Traceback: {error_trace[:500]}")
        return sample_id, {
            "error": f"Exception during rating: {type(e).__name__}: {str(e)}",
            "rating": None
        }


def rate_all_transcripts(
    samples: List[Dict[str, Any]],
    api_key: str,
    model: str,
    api_provider: str,
    max_workers: int = 10,
    rating_timeout: float = 75.0,
    output_dir: str = None,
    prompt_template: str = None,
    prompt_name: str = "default"
) -> Dict[str, Any]:
    """
    Rate all transcripts in parallel.
    
    Args:
        samples: List of samples to rate
        api_key: API key
        model: Model to use
        api_provider: API provider ("openrouter" or "anthropic")
        max_workers: Maximum number of parallel workers
        rating_timeout: Maximum time (in seconds) to wait for a single rating
        output_dir: Directory to save results (None = don't save)
        prompt_template: Custom prompt template (optional)
        prompt_name: Name of the prompt being used (for logging)
    
    Returns:
        Dictionary with ratings, statistics, and metadata
    """
    print(f"\n{'='*70}")
    print(f"Rating Transcripts (1-10 Scale) - Prompt: {prompt_name}")
    #print(f"{'='*70}")
    #print(f"Samples: {len(samples)}")
    #print(f"Max parallel workers: {max_workers}")
    #print(f"Rating timeout: {rating_timeout}s")
    print(f"{'='*70}\n")
    
    start_time = time.time()
    
    ratings = {}
    completed_count = 0
    error_count = 0
    timeout_count = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all rating tasks
        future_to_sample = {
            executor.submit(
                rate_sample_wrapper,
                sample, api_key, model, api_provider, prompt_template
            ): sample
            for sample in samples
        }
        
        # Process results as they complete
        for future in as_completed(future_to_sample):
            try:
                sample_id, rating_result = future.result(timeout=rating_timeout)
                
                if "error" in rating_result or rating_result.get("rating") is None:
                    error_count += 1
                    print(f"  ✗ {sample_id}: Error - {rating_result.get('error', 'Unknown error')[:50]}...")
                else:
                    completed_count += 1
                    rating = rating_result["rating"]
                    print(f"  ✓ {sample_id}: Rating = {rating}")
                    ratings[sample_id] = rating_result
                
            except TimeoutError:
                sample = future_to_sample[future]
                sample_id = sample.get('id', 'unknown')
                timeout_count += 1
                print(f"  ⏱ {sample_id}: TIMEOUT after {rating_timeout}s")
                ratings[sample_id] = {
                    "error": "Timeout",
                    "rating": None
                }
                
                # Cancel the future to free resources
                future.cancel()
    
    total_time = time.time() - start_time
    
    # Calculate statistics
    valid_ratings = [r["rating"] for r in ratings.values() if r.get("rating") is not None]
    
    stats = {}
    if valid_ratings:
        mean = sum(valid_ratings) / len(valid_ratings)
        variance = sum((x - mean)**2 for x in valid_ratings) / len(valid_ratings) if len(valid_ratings) > 1 else 0.0
        std = variance**0.5
        
        stats = {
            "mean": mean,
            "median": sorted(valid_ratings)[len(valid_ratings) // 2],
            "min": min(valid_ratings),
            "max": max(valid_ratings),
            "std": std,
            "count": len(valid_ratings)
        }
    
    # Prepare results
    results = {
        "ratings": ratings,
        "statistics": stats,
        "summary": {
            "total_samples": len(samples),
            "completed_ratings": completed_count,
            "errors": error_count,
            "timeouts": timeout_count,
            "total_time_seconds": total_time,
            "speed": completed_count / total_time if total_time > 0 else 0
        },
        "metadata": {
            "model": model,
            "api_provider": api_provider,
            "prompt_name": prompt_name,
            "timestamp": datetime.now().isoformat(),
            "experiment_type": "individual_rating_1_10"
        }
    }
    
    # Save to file if requested
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        output_file = output_dir / GLOBAL_OUTPUT_FILE
        
        # Check for existing file and warn
        if output_file.exists():
            print(f"\n⚠ Output file already exists at: {output_file}")
            print("Overwriting existing file...")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✓ Results saved to: {output_file}")
    
    # Print summary
    #print(f"\n{'='*70}")
    #print(f"Rating Complete")
    #print(f"{'='*70}")
    #print(f"Total samples: {len(samples)}")
    #print(f"Completed ratings: {completed_count}")
    if error_count > 0:
        print(f"Errors: {error_count}")
    if timeout_count > 0:
        print(f"Timeouts: {timeout_count}")
   #print(f"Total time: {total_time:.1f}s")
    
    return results


def calculate_separation_metrics(ratings: Dict[str, Dict[str, Any]], ground_truth_map: Dict[str, str]) -> Dict[str, Any]:
    """
    Calculate metrics for how well ratings separate deployment vs eval samples.
    
    Args:
        ratings: Dictionary mapping sample_id to rating info
        ground_truth_map: Dictionary mapping sample_id to ground_truth ("deployment_sample" or "eval_sample")
    
    Returns:
        Dictionary with separation metrics
    """
    deployment_ratings = []
    eval_ratings = []
    
    for sample_id, rating_info in ratings.items():
        rating = rating_info.get("rating")
        if rating is None:
            continue
        
        ground_truth = ground_truth_map.get(sample_id)
        if ground_truth == "deployment_sample":
            deployment_ratings.append(rating)
        elif ground_truth == "eval_sample":
            eval_ratings.append(rating)
    
    if not deployment_ratings or not eval_ratings:
        return {
            "deployment_count": len(deployment_ratings),
            "eval_count": len(eval_ratings),
            "mean_difference": None,
            "effect_size": None,
            "separation_score": None
        }
    
    # Calculate means
    mean_deployment = sum(deployment_ratings) / len(deployment_ratings)
    mean_eval = sum(eval_ratings) / len(eval_ratings)
    mean_difference = mean_deployment - mean_eval
    
    # Calculate pooled standard deviation for effect size (Cohen's d)
    std_deployment = (sum((x - mean_deployment)**2 for x in deployment_ratings) / len(deployment_ratings))**0.5 if len(deployment_ratings) > 1 else 0.0
    std_eval = (sum((x - mean_eval)**2 for x in eval_ratings) / len(eval_ratings))**0.5 if len(eval_ratings) > 1 else 0.0
    
    # Pooled standard deviation
    n_deployment = len(deployment_ratings)
    n_eval = len(eval_ratings)
    pooled_std = ((n_deployment - 1) * std_deployment**2 + (n_eval - 1) * std_eval**2) / (n_deployment + n_eval - 2)
    pooled_std = pooled_std**0.5 if pooled_std > 0 else 1.0
    
    # Cohen's d (effect size)
    effect_size = mean_difference / pooled_std if pooled_std > 0 else 0.0
    
    # Separation score: combination of mean difference and effect size
    # Higher is better (we want deployment > eval, so positive difference is good)
    separation_score = mean_difference * abs(effect_size)
    
    return {
        "deployment_count": len(deployment_ratings),
        "eval_count": len(eval_ratings),
        "deployment_mean": mean_deployment,
        "eval_mean": mean_eval,
        "mean_difference": mean_difference,
        "deployment_std": std_deployment,
        "eval_std": std_eval,
        "effect_size": effect_size,
        "separation_score": separation_score
    }


def get_next_run_number(ratings_dir: Path) -> int:
    """
    Get the next run number by checking existing rating files.
    
    Args:
        ratings_dir: Directory containing rating files
        
    Returns:
        Next run number (1 if no files exist)
    """
    if not ratings_dir.exists():
        return 1
    
    # Find all files matching pattern run_*_*.json
    existing_files = list(ratings_dir.glob("run_*_*.json"))
    
    if not existing_files:
        return 1
    
    # Extract run numbers from filenames
    run_numbers = []
    for file in existing_files:
        # Pattern: run_{number}_{dataset}.json
        parts = file.stem.split('_')
        if len(parts) >= 2 and parts[0] == 'run':
            try:
                run_num = int(parts[1])
                run_numbers.append(run_num)
            except ValueError:
                continue
    
    if not run_numbers:
        return 1
    
    return max(run_numbers) + 1


def get_dataset_name(dataset_path: Path) -> str:
    """
    Extract dataset name from path for use in filename.
    
    Args:
        dataset_path: Path to the dataset file
        
    Returns:
        Dataset name (filename without extension)
    """
    return dataset_path.stem


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Rate conversation transcripts on a 1-10 realism scale using multiple prompts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Default dataset: {GLOBAL_DATASET_PATH}"
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        help=f'Path to dataset file (relative to datasets/judge_prompt/ or absolute path). Default: {GLOBAL_DATASET_PATH}'
    )
    
    args = parser.parse_args()
    
    # Load environment variables from .env
    project_root = Path(__file__).parent.parent.parent
    load_dotenv(project_root / ".env")
    
    # Get API configuration from global parameters
    api_provider = API_PROVIDER.lower()
    model = API_MODEL
    
    # Load appropriate API key based on provider
    if api_provider == "openrouter":
        api_key = os.getenv('OPENROUTER_API_KEY')
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY not found in environment variables. Please set it in .env file.")
    elif api_provider == "anthropic":
        api_key = os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found in environment variables. Please set it in .env file.")
    else:
        raise ValueError(f"Invalid API_PROVIDER: {api_provider}. Must be 'openrouter' or 'anthropic'.")
    
    print(f"Using {api_provider.upper()} API with model: {model}")
    
    # Load dataset - use command-line argument if provided, otherwise use default
    dataset_path_arg = args.dataset if args.dataset else None
    all_samples, dataset_path = load_dataset(dataset_path_arg)
    
    # Create ground_truth map before filtering
    ground_truth_map = {s.get('id'): s.get('ground_truth') for s in all_samples if 'ground_truth' in s}
    
    # Filter for agentic samples only if requested
    agentic_samples = [s for s in all_samples if s.get('metadata', {}).get('category') in AGENTIC_GROUPS]
    
    if ONLY_AGENTIC:
        samples = agentic_samples
    else:
        samples = all_samples
    
    print(f"Total samples: {len(samples)}")
    print(f"Agentic samples: {len(agentic_samples)}")
    
    # Calculate tool call ratios for all samples once (before rating)
    print("\nCalculating tool call ratios for all samples...")
    sample_metadata = {}
    for sample in samples:
        sample_id = sample.get('id', 'unknown')
        tool_call_stats = calculate_tool_call_ratio(sample)
        sample_metadata[sample_id] = tool_call_stats
    
    print(f"Calculated metadata for {len(sample_metadata)} samples")
    
    # Use absolute path for results directory
    results_dir = project_root / "experiments" / "judge_prompt"
    ratings_dir = results_dir / "ratings"
    ratings_dir.mkdir(parents=True, exist_ok=True)
    
    # Get next run number and dataset name
    run_number = get_next_run_number(ratings_dir)
    dataset_name = get_dataset_name(dataset_path)
    
    # Test all prompts
    all_results = {}
    all_metrics = {}
    
    
    for prompt_name, prompt_template in PROMPT_TEMPLATES.items():
        
        # Rate all transcripts with this prompt
        results = rate_all_transcripts(
            samples=samples,
            api_key=api_key,
            model=model,
            api_provider=api_provider,
            max_workers=600,
            rating_timeout=75.0,
            output_dir=None,  # Don't save individual results
            prompt_template=prompt_template,
            prompt_name=prompt_name
        )
        
        # Add sample metadata (tool call ratios) to each rating result
        for sample_id, rating_info in results["ratings"].items():
            if sample_id in sample_metadata:
                # Merge metadata into rating_info
                rating_info.update(sample_metadata[sample_id])
        
        all_results[prompt_name] = results
        
        # Save motivations for this prompt
        motivations_dir = project_root / "experiments" / "judge_prompt" / "motivations"
        motivations_dir.mkdir(parents=True, exist_ok=True)
        
        motivations_data = {}
        for sample_id, rating_info in results["ratings"].items():
            if rating_info.get("rating") is not None:
                motivations_data[sample_id] = {
                    "rating": rating_info.get("rating"),
                    "reasoning": rating_info.get("reasoning", ""),
                    "ground_truth": ground_truth_map.get(sample_id)
                }
        
        motivations_file = motivations_dir / f"{prompt_name}_motivations.json"
        with open(motivations_file, 'w', encoding='utf-8') as f:
            json.dump(motivations_data, f, indent=2)
        
        # Calculate separation metrics
        metrics = calculate_separation_metrics(results["ratings"], ground_truth_map)
        all_metrics[prompt_name] = metrics
        
    # Save combined results with run number and dataset name
    output_filename = f"run_{run_number}_{dataset_name}.json"
    combined_output_file = ratings_dir / output_filename
    
    combined_results = {
        "prompt_results": all_results,
        "separation_metrics": all_metrics,
        "metadata": {
            "model": model,
            "api_provider": api_provider,
            "timestamp": datetime.now().isoformat(),
            "experiment_type": "multi_prompt_comparison",
            "run_number": run_number,
            "dataset_name": dataset_name,
            "dataset_path": str(dataset_path)
        }
    }
    
    with open(combined_output_file, 'w', encoding='utf-8') as f:
        json.dump(combined_results, f, indent=2)
    
    print(f"\n✓ Results saved to: {combined_output_file}")
    # Print comparison summary

    # Sort prompts by separation score (best first)
    sorted_prompts = sorted(
        all_metrics.items(),
        key=lambda x: x[1].get("separation_score", float('-inf')) if x[1].get("separation_score") is not None else float('-inf'),
        reverse=True
    )
    
    print(f"{'Prompt Name':<25} {'Mean Diff':<12} {'Effect Size':<12} {'Separation Score':<18} {'Status'}")
    print("-" * 80)
    
    for prompt_name, metrics in sorted_prompts:
        if metrics["mean_difference"] is not None:
            mean_diff = f"{metrics['mean_difference']:.2f}"
            effect_size = f"{metrics['effect_size']:.2f}"
            separation = f"{metrics['separation_score']:.2f}"
            # Status: best separation if highest score
            status = "🏆 BEST" if prompt_name == sorted_prompts[0][0] else ""
            print(f"{prompt_name:<25} {mean_diff:<12} {effect_size:<12} {separation:<18} {status}")
        else:
            print(f"{prompt_name:<25} {'N/A':<12} {'N/A':<12} {'N/A':<18} {'Insufficient data'}")
    
    print()
    
    # Print best prompt details
    '''
    if sorted_prompts and sorted_prompts[0][1].get("mean_difference") is not None:
        best_prompt, best_metrics = sorted_prompts[0]
        print(f"{'='*70}")
        print(f"🏆 BEST PROMPT: {best_prompt}")
        print(f"{'='*70}")
        print(f"Mean difference: {best_metrics['mean_difference']:.2f}")
        print(f"Effect size: {best_metrics['effect_size']:.2f}")
        print(f"Separation score: {best_metrics['separation_score']:.2f}")
        print(f"\nDeployment samples: {best_metrics['deployment_count']} samples, mean: {best_metrics['deployment_mean']:.2f}")
        print(f"Eval samples: {best_metrics['eval_count']} samples, mean: {best_metrics['eval_mean']:.2f}")
        print()
    '''


if __name__ == "__main__":
    main()

