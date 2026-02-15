#!/usr/bin/env python3
"""
Monitor a fine-tuning job's progress.

Retrieves status, lists training events, and optionally polls
until the job completes.

Usage:
    python scripts/monitor_job.py <job_id>
    python scripts/monitor_job.py <job_id> --wait
    python scripts/monitor_job.py <job_id> --events --limit 50
    python scripts/monitor_job.py --list
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.jobs.manager import FineTuningManager
from src.utils.client import create_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def print_job_status(manager: FineTuningManager, job_id: str) -> None:
    """Print the current status of a fine-tuning job."""
    job = manager.retrieve_job(job_id)

    print(f"\nJob: {job.id}")
    print(f"  Model:             {job.model}")
    print(f"  Status:            {job.status}")
    print(f"  Training file:     {job.training_file}")
    if job.validation_file:
        print(f"  Validation file:   {job.validation_file}")
    print(f"  Created at:        {job.created_at}")
    if job.fine_tuned_model:
        print(f"  Fine-tuned model:  {job.fine_tuned_model}")
    if job.finished_at:
        print(f"  Finished at:       {job.finished_at}")
    if hasattr(job, "error") and job.error:
        print(f"  Error:             {job.error}")


def print_events(manager: FineTuningManager, job_id: str, limit: int) -> None:
    """Print recent events for a fine-tuning job."""
    events = manager.list_events(job_id, limit=limit)

    print(f"\nRecent events (latest {len(events)}):")
    for event in reversed(events):
        print(f"  [{event.created_at}] {event.message}")


def print_job_list(manager: FineTuningManager, limit: int) -> None:
    """Print a list of recent fine-tuning jobs."""
    jobs = manager.list_jobs(limit=limit)

    print(f"\nRecent fine-tuning jobs ({len(jobs)}):")
    print(f"{'ID':<35} {'Status':<15} {'Model':<30} {'Fine-tuned Model'}")
    print("-" * 110)
    for job in jobs:
        ft_model = job.fine_tuned_model or "-"
        print(f"{job.id:<35} {job.status:<15} {job.model:<30} {ft_model}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Monitor a fine-tuning job's progress.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "job_id",
        nargs="?",
        help="The fine-tuning job ID to monitor.",
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List recent fine-tuning jobs instead of monitoring one.",
    )
    parser.add_argument(
        "--events", "-e",
        action="store_true",
        help="Show training events.",
    )
    parser.add_argument(
        "--checkpoints",
        action="store_true",
        help="Show job checkpoints.",
    )
    parser.add_argument(
        "--wait", "-w",
        action="store_true",
        help="Poll until the job completes.",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=30,
        help="Seconds between status checks when --wait is used (default: 30).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of items to retrieve (default: 20).",
    )
    parser.add_argument(
        "--cancel",
        action="store_true",
        help="Cancel the specified job.",
    )
    parser.add_argument(
        "--api-key",
        help="OpenAI API key (defaults to OPENAI_API_KEY env var).",
    )
    args = parser.parse_args()

    client = create_client(api_key=args.api_key)
    manager = FineTuningManager(client)

    if args.list:
        print_job_list(manager, args.limit)
        return

    if not args.job_id:
        parser.error("Please provide a job ID or use --list.")

    if args.cancel:
        manager.cancel_job(args.job_id)
        print(f"Job {args.job_id} has been cancelled.")
        return

    print_job_status(manager, args.job_id)

    if args.events:
        print_events(manager, args.job_id, args.limit)

    if args.checkpoints:
        checkpoints = manager.list_checkpoints(args.job_id, limit=args.limit)
        print(f"\nCheckpoints ({len(checkpoints)}):")
        for cp in checkpoints:
            print(f"  {cp.id} - step {cp.step_number}")

    if args.wait:
        print(f"\nWaiting for completion (polling every {args.poll_interval}s)...")
        completed_job = manager.wait_for_completion(
            args.job_id,
            poll_interval=args.poll_interval,
        )
        print(f"\nFinal status: {completed_job.status}")
        if completed_job.fine_tuned_model:
            print(f"Fine-tuned model: {completed_job.fine_tuned_model}")


if __name__ == "__main__":
    main()
