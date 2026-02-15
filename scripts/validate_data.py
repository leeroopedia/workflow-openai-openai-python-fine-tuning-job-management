#!/usr/bin/env python3
"""
Validate training data for fine-tuning.

Checks a JSONL file for format correctness, required fields,
and common issues before uploading to OpenAI.

Usage:
    python scripts/validate_data.py data/training_data.jsonl
    python scripts/validate_data.py --file data/training_data.jsonl --verbose
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.validator import validate_training_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a JSONL training data file for OpenAI fine-tuning.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "file",
        nargs="?",
        help="Path to the JSONL training data file.",
    )
    parser.add_argument(
        "--file", "-f",
        dest="file_flag",
        help="Path to the JSONL training data file (alternative to positional arg).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show all errors and warnings in detail.",
    )
    args = parser.parse_args()

    file_path = args.file or args.file_flag
    if not file_path:
        parser.error("Please provide a path to the training data file.")

    result = validate_training_file(file_path)

    print(f"\n{'='*60}")
    print(f"Validation Report: {file_path}")
    print(f"{'='*60}")
    print(f"Total examples: {result.total_examples}")
    print(f"Errors:         {len(result.errors)}")
    print(f"Warnings:       {len(result.warnings)}")
    print(f"Status:         {'PASS' if result.is_valid else 'FAIL'}")
    print(f"{'='*60}")

    if args.verbose or not result.is_valid:
        if result.errors:
            print("\nErrors:")
            for err in result.errors:
                print(f"  {err}")

        if result.warnings:
            print("\nWarnings:")
            for warn in result.warnings:
                print(f"  {warn}")

    if not result.is_valid:
        print("\nFix the errors above before uploading.")
        sys.exit(1)
    else:
        print("\nData is valid and ready for upload.")


if __name__ == "__main__":
    main()
