#!/usr/bin/env python3
"""
Upload training data and create a fine-tuning job.

End-to-end script that validates training data, uploads it to OpenAI,
creates a fine-tuning job, and optionally monitors it to completion.

Usage:
    python scripts/upload_and_train.py --config config/default.yaml
    python scripts/upload_and_train.py --training-file data/train.jsonl --model gpt-4o-mini-2024-07-18
    python scripts/upload_and_train.py --config config/default.yaml --wait
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.validator import validate_training_file
from src.jobs.manager import FineTuningManager
from src.utils.client import create_client
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload training data and create a fine-tuning job.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c",
        default="config/default.yaml",
        help="Path to the YAML config file (default: config/default.yaml).",
    )
    parser.add_argument(
        "--training-file",
        help="Path to JSONL training file (overrides config).",
    )
    parser.add_argument(
        "--validation-file",
        help="Path to JSONL validation file (overrides config).",
    )
    parser.add_argument(
        "--model",
        help="Base model to fine-tune (overrides config).",
    )
    parser.add_argument(
        "--suffix",
        help="Custom suffix for the fine-tuned model name.",
    )
    parser.add_argument(
        "--wait", "-w",
        action="store_true",
        help="Wait for the job to complete (polls periodically).",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip training data validation.",
    )
    parser.add_argument(
        "--api-key",
        help="OpenAI API key (defaults to OPENAI_API_KEY env var).",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # CLI overrides
    training_file = args.training_file or config.get("training_file")
    validation_file = args.validation_file or config.get("validation_file")
    model = args.model or config.get("model", "gpt-4o-mini-2024-07-18")
    suffix = args.suffix or config.get("suffix")

    if not training_file:
        parser.error("Training file is required (--training-file or set in config).")

    # Validate training data
    if not args.skip_validation:
        logger.info("Validating training data...")
        result = validate_training_file(training_file)
        if not result.is_valid:
            logger.error("Training data validation failed. Use --skip-validation to bypass.")
            for err in result.errors:
                logger.error("  %s", err)
            sys.exit(1)
        logger.info("Validation passed: %d examples.", result.total_examples)

    # Initialize client and manager
    client = create_client(api_key=args.api_key)
    manager = FineTuningManager(client)

    # Upload training file
    training_file_id = manager.upload_training_file(training_file)

    # Upload validation file if provided
    validation_file_id = None
    if validation_file:
        validation_file_id = manager.upload_training_file(validation_file)

    # Read hyperparameters from config
    hp = config.get("hyperparameters", {})

    # Create the fine-tuning job
    job = manager.create_job(
        training_file_id=training_file_id,
        model=model,
        validation_file_id=validation_file_id,
        suffix=suffix,
        seed=config.get("seed"),
        n_epochs=hp.get("n_epochs", "auto"),
        batch_size=hp.get("batch_size", "auto"),
        learning_rate_multiplier=hp.get("learning_rate_multiplier", "auto"),
        metadata=config.get("metadata"),
    )

    print(f"\nFine-tuning job created:")
    print(f"  Job ID: {job.id}")
    print(f"  Model:  {job.model}")
    print(f"  Status: {job.status}")

    if args.wait:
        monitoring = config.get("monitoring", {})
        poll_interval = monitoring.get("poll_interval_seconds", 30)
        show_events = monitoring.get("show_events", True)

        print(f"\nWaiting for job completion (polling every {poll_interval}s)...")
        completed_job = manager.wait_for_completion(
            job.id,
            poll_interval=poll_interval,
            show_events=show_events,
        )
        print(f"\nFinal status: {completed_job.status}")
        if completed_job.fine_tuned_model:
            print(f"Fine-tuned model: {completed_job.fine_tuned_model}")
    else:
        print(f"\nJob is running. Monitor with:")
        print(f"  python scripts/monitor_job.py {job.id}")


if __name__ == "__main__":
    main()
