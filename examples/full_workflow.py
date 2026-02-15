#!/usr/bin/env python3
"""
Complete fine-tuning workflow example.

Demonstrates the end-to-end process: validate data, upload,
create a fine-tuning job, monitor it, and test the resulting model.

Prerequisites:
    - Set the OPENAI_API_KEY environment variable
    - Prepare a JSONL training file

Usage:
    export OPENAI_API_KEY="sk-..."
    python examples/full_workflow.py
"""

import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.validator import validate_training_file
from src.jobs.manager import FineTuningManager
from src.models.inference import run_inference
from src.utils.client import create_client


def main() -> None:
    # -------------------------------------------------------
    # Step 1: Validate training data
    # -------------------------------------------------------
    training_file = "examples/example_training_data.jsonl"
    print("Step 1: Validating training data...")

    result = validate_training_file(training_file)
    print(f"  Examples: {result.total_examples}")
    print(f"  Valid: {result.is_valid}")

    if not result.is_valid:
        print("  Errors found:")
        for err in result.errors:
            print(f"    {err}")
        return

    # -------------------------------------------------------
    # Step 2: Upload training file
    # -------------------------------------------------------
    print("\nStep 2: Uploading training file...")
    client = create_client()
    manager = FineTuningManager(client)

    file_id = manager.upload_training_file(training_file)
    print(f"  File ID: {file_id}")

    # -------------------------------------------------------
    # Step 3: Create fine-tuning job
    # -------------------------------------------------------
    print("\nStep 3: Creating fine-tuning job...")
    job = manager.create_job(
        training_file_id=file_id,
        model="gpt-4o-mini-2024-07-18",
        suffix="customer-support-demo",
        n_epochs=3,
    )
    print(f"  Job ID: {job.id}")
    print(f"  Status: {job.status}")

    # -------------------------------------------------------
    # Step 4: Monitor job progress
    # -------------------------------------------------------
    print("\nStep 4: Monitoring job progress...")
    completed_job = manager.wait_for_completion(
        job.id,
        poll_interval=30,
        show_events=True,
    )
    print(f"  Final status: {completed_job.status}")

    if completed_job.status != "succeeded":
        print("  Job did not succeed. Check events for details.")
        return

    # -------------------------------------------------------
    # Step 5: Test the fine-tuned model
    # -------------------------------------------------------
    model_id = completed_job.fine_tuned_model
    print(f"\nStep 5: Testing fine-tuned model ({model_id})...")

    completion = run_inference(
        client=client,
        model=model_id,
        messages=[
            {"role": "system", "content": "You are a customer support assistant for a software company."},
            {"role": "user", "content": "How do I change my email address?"},
        ],
        temperature=0.7,
    )

    response = completion.choices[0].message.content
    print(f"  Response: {response}")
    print("\nWorkflow complete!")


if __name__ == "__main__":
    main()
