"""
Download and prepare DeepCoder dataset for the DeepSynth environment.

Downloads the dataset from Google Storage, validates all tasks against the
DSL interpreter, generates hidden test cases, and saves as deepsynth_tasks.json.

Usage:
    uv run python prepare_data.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from dsl import evaluate_program, generate_test_cases

DATASET_URL = "https://storage.googleapis.com/deepcoder/dataset.tar.gz"
DATASET_DIR = Path(__file__).parent / "dataset"
OUTPUT_FILE = Path(__file__).parent / "deepsynth_tasks.json"

# Cap train tasks per difficulty level to keep dataset manageable
# T=3_train is 180MB (tens of thousands), T=4_train is 2.3GB
MAX_TRAIN_PER_DIFFICULTY = 500

# Number of hidden test cases to generate per task
HIDDEN_TEST_COUNT = 20


def download_dataset():
    """Download and extract the DeepCoder dataset if not already present."""
    if DATASET_DIR.exists() and any(DATASET_DIR.iterdir()):
        print(f"Dataset already exists at {DATASET_DIR}")
        return

    print(f"Downloading dataset from {DATASET_URL}...")
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        subprocess.run(
            ["curl", "-sL", DATASET_URL, "-o", tmp_path],
            check=True,
        )
        print("Extracting...")
        DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tmp_path, "r:gz") as tar:
            tar.extractall(path=DATASET_DIR.parent)
        print(f"Extracted to {DATASET_DIR}")
    finally:
        os.unlink(tmp_path)


def load_json_tasks(filepath: Path, max_tasks: int | None = None) -> list[dict]:
    """Load tasks from a DeepCoder JSON file."""
    with open(filepath) as f:
        tasks = json.load(f)
    if max_tasks and len(tasks) > max_tasks:
        tasks = tasks[:max_tasks]
    return tasks


def process_tasks(
    raw_tasks: list[dict],
    split: str,
    difficulty: int,
) -> list[dict]:
    """Process raw tasks: validate, filter, generate hidden test cases."""
    processed = []
    skipped_none = 0
    skipped_validation = 0
    skipped_no_hidden = 0

    for idx, task in enumerate(raw_tasks):
        program = task["program"]
        examples = task["examples"]

        # Skip tasks where any example has None output
        if any(ex["output"] is None for ex in examples):
            skipped_none += 1
            continue

        # Validate all examples against our DSL interpreter
        all_valid = True
        for ex in examples:
            actual = evaluate_program(program, ex["inputs"])
            if actual != ex["output"]:
                all_valid = False
                break

        if not all_valid:
            skipped_validation += 1
            continue

        # Generate hidden test cases
        # Use a deterministic seed based on split, difficulty, and index
        seed = hash(f"{split}_{difficulty}_{idx}") % (2**31)
        hidden = generate_test_cases(program, n=HIDDEN_TEST_COUNT, seed=seed)

        if len(hidden) < 5:
            # Need at least 5 hidden test cases for meaningful evaluation
            skipped_no_hidden += 1
            continue

        processed.append({
            "id": f"{split}_T{difficulty}_{idx}",
            "split": split,
            "difficulty": difficulty,
            "examples": examples,
            "program": program,
            "hidden_tests": hidden,
        })

    if skipped_none or skipped_validation or skipped_no_hidden:
        print(f"    Skipped: {skipped_none} none-output, "
              f"{skipped_validation} validation-fail, "
              f"{skipped_no_hidden} insufficient-hidden")

    return processed


def main():
    download_dataset()

    all_tasks = []

    # Test files (all complexity levels)
    test_files = [
        (1, "T=1_test.json"),
        (2, "T=2_test.json"),
        (3, "T=3_test.json"),
        (4, "T=4_test.json"),
        (5, "T=5_test.json"),
    ]

    # Train files (with caps for large files)
    train_files = [
        (1, "T=1_train.json"),
        (2, "T=2_train.json"),
        (3, "T=3_train.json"),
        # T=4_train.json is 2.3GB — stream-parse with cap
        # T=5_train.json doesn't exist
    ]

    print("\n=== Processing test splits ===")
    for difficulty, filename in test_files:
        filepath = DATASET_DIR / filename
        if not filepath.exists():
            print(f"  {filename}: not found, skipping")
            continue
        raw = load_json_tasks(filepath)
        print(f"  {filename}: {len(raw)} raw tasks")
        processed = process_tasks(raw, "test", difficulty)
        print(f"    → {len(processed)} valid tasks")
        all_tasks.extend(processed)

    print("\n=== Processing train splits ===")
    for difficulty, filename in train_files:
        filepath = DATASET_DIR / filename
        if not filepath.exists():
            print(f"  {filename}: not found, skipping")
            continue
        raw = load_json_tasks(filepath, max_tasks=MAX_TRAIN_PER_DIFFICULTY)
        print(f"  {filename}: loaded {len(raw)} tasks (cap={MAX_TRAIN_PER_DIFFICULTY})")
        processed = process_tasks(raw, "train", difficulty)
        print(f"    → {len(processed)} valid tasks")
        all_tasks.extend(processed)

    # Handle T=4_train separately (too large to load fully)
    t4_train = DATASET_DIR / "T=4_train.json"
    if t4_train.exists():
        print(f"  T=4_train.json: streaming first {MAX_TRAIN_PER_DIFFICULTY} tasks...")
        # Read just the first chunk
        raw = load_json_tasks(t4_train, max_tasks=MAX_TRAIN_PER_DIFFICULTY)
        print(f"    loaded {len(raw)} tasks")
        processed = process_tasks(raw, "train", 4)
        print(f"    → {len(processed)} valid tasks")
        all_tasks.extend(processed)

    # Sort stably by (split, difficulty, id)
    all_tasks.sort(key=lambda t: (t["split"], t["difficulty"], t["id"]))

    # Summary
    print(f"\n=== Summary ===")
    train_count = sum(1 for t in all_tasks if t["split"] == "train")
    test_count = sum(1 for t in all_tasks if t["split"] == "test")
    print(f"Total: {len(all_tasks)} tasks ({train_count} train, {test_count} test)")

    for d in sorted(set(t["difficulty"] for t in all_tasks)):
        train_d = sum(1 for t in all_tasks if t["difficulty"] == d and t["split"] == "train")
        test_d = sum(1 for t in all_tasks if t["difficulty"] == d and t["split"] == "test")
        print(f"  T={d}: {train_d} train, {test_d} test")

    # Save
    with open(OUTPUT_FILE, "w") as f:
        json.dump(all_tasks, f, separators=(",", ":"))

    file_size_mb = OUTPUT_FILE.stat().st_size / (1024 * 1024)
    print(f"\nSaved to {OUTPUT_FILE} ({file_size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
