"""
Fine-tuning job manager.

Orchestrates the full fine-tuning lifecycle: file upload, job creation,
progress monitoring, and model retrieval.
"""

import logging
import time
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI
from openai.types.fine_tuning import FineTuningJob, FineTuningJobEvent

logger = logging.getLogger(__name__)


class FineTuningManager:
    """
    Manages the complete fine-tuning lifecycle through the OpenAI API.

    Handles file uploads, job creation, progress monitoring, and provides
    access to the resulting fine-tuned model.

    Args:
        client: An initialized OpenAI client instance.
    """

    def __init__(self, client: OpenAI) -> None:
        self.client = client

    def upload_training_file(
        self,
        file_path: str | Path,
        purpose: str = "fine-tune",
    ) -> str:
        """
        Upload a training data file to OpenAI.

        For files under 512MB, uses the standard file upload API.
        For larger files, automatically switches to chunked upload.

        Args:
            file_path: Path to the JSONL training data file.
            purpose: File purpose (default: "fine-tune").

        Returns:
            The uploaded file ID.
        """
        file_path = Path(file_path)
        file_size = file_path.stat().st_size
        size_mb = file_size / (1024 * 1024)

        logger.info("Uploading training file: %s (%.1f MB)", file_path.name, size_mb)

        if size_mb > 512:
            logger.info("File exceeds 512MB, using chunked upload...")
            upload = self.client.uploads.upload_file_chunked(
                file=file_path,
                mime_type="application/jsonl",
                purpose=purpose,
            )
            file_id = upload.file.id if upload.file else upload.id
            logger.info("Chunked upload complete. File ID: %s", file_id)
        else:
            with open(file_path, "rb") as f:
                file_obj = self.client.files.create(file=f, purpose=purpose)
            file_id = file_obj.id
            logger.info("Upload complete. File ID: %s", file_id)

        return file_id

    def create_job(
        self,
        training_file_id: str,
        model: str = "gpt-4o-mini-2024-07-18",
        validation_file_id: Optional[str] = None,
        suffix: Optional[str] = None,
        seed: Optional[int] = None,
        n_epochs: int | str = "auto",
        batch_size: int | str = "auto",
        learning_rate_multiplier: float | str = "auto",
        metadata: Optional[dict[str, str]] = None,
    ) -> FineTuningJob:
        """
        Create a new fine-tuning job.

        Args:
            training_file_id: File ID of the uploaded training data.
            model: Base model to fine-tune.
            validation_file_id: Optional file ID for validation data.
            suffix: Custom suffix for the fine-tuned model name (max 64 chars).
            seed: Random seed for reproducibility.
            n_epochs: Number of training epochs (int or "auto").
            batch_size: Training batch size (int or "auto").
            learning_rate_multiplier: Learning rate multiplier (float or "auto").
            metadata: Key-value metadata for tracking (max 16 pairs).

        Returns:
            The created FineTuningJob object.
        """
        hyperparameters: dict[str, Any] = {}
        if n_epochs != "auto":
            hyperparameters["n_epochs"] = n_epochs
        if batch_size != "auto":
            hyperparameters["batch_size"] = batch_size
        if learning_rate_multiplier != "auto":
            hyperparameters["learning_rate_multiplier"] = learning_rate_multiplier

        kwargs: dict[str, Any] = {
            "model": model,
            "training_file": training_file_id,
        }

        if hyperparameters:
            kwargs["hyperparameters"] = hyperparameters
        if validation_file_id:
            kwargs["validation_file"] = validation_file_id
        if suffix:
            kwargs["suffix"] = suffix
        if seed is not None:
            kwargs["seed"] = seed
        if metadata:
            kwargs["metadata"] = metadata

        logger.info("Creating fine-tuning job with model=%s, training_file=%s",
                     model, training_file_id)

        job = self.client.fine_tuning.jobs.create(**kwargs)

        logger.info("Job created: id=%s, status=%s", job.id, job.status)
        return job

    def retrieve_job(self, job_id: str) -> FineTuningJob:
        """
        Retrieve the current state of a fine-tuning job.

        Args:
            job_id: The fine-tuning job ID.

        Returns:
            The FineTuningJob object with current status.
        """
        return self.client.fine_tuning.jobs.retrieve(job_id)

    def list_jobs(self, limit: int = 20) -> list[FineTuningJob]:
        """
        List recent fine-tuning jobs.

        Args:
            limit: Maximum number of jobs to return.

        Returns:
            List of FineTuningJob objects.
        """
        page = self.client.fine_tuning.jobs.list(limit=limit)
        return list(page)

    def list_events(self, job_id: str, limit: int = 20) -> list[FineTuningJobEvent]:
        """
        List events for a fine-tuning job.

        Args:
            job_id: The fine-tuning job ID.
            limit: Maximum number of events to return.

        Returns:
            List of FineTuningJobEvent objects.
        """
        page = self.client.fine_tuning.jobs.list_events(job_id, limit=limit)
        return list(page)

    def list_checkpoints(self, job_id: str, limit: int = 10) -> list[Any]:
        """
        List checkpoints for a fine-tuning job.

        Args:
            job_id: The fine-tuning job ID.
            limit: Maximum number of checkpoints to return.

        Returns:
            List of checkpoint objects.
        """
        page = self.client.fine_tuning.jobs.checkpoints.list(job_id, limit=limit)
        return list(page)

    def cancel_job(self, job_id: str) -> FineTuningJob:
        """
        Cancel a running fine-tuning job.

        Args:
            job_id: The fine-tuning job ID.

        Returns:
            The cancelled FineTuningJob object.
        """
        logger.info("Cancelling job: %s", job_id)
        job = self.client.fine_tuning.jobs.cancel(job_id)
        logger.info("Job %s cancelled. Status: %s", job.id, job.status)
        return job

    def wait_for_completion(
        self,
        job_id: str,
        poll_interval: int = 30,
        show_events: bool = True,
    ) -> FineTuningJob:
        """
        Poll a fine-tuning job until it reaches a terminal state.

        Periodically checks the job status and optionally displays
        training events (loss metrics, progress updates).

        Args:
            job_id: The fine-tuning job ID.
            poll_interval: Seconds between status checks.
            show_events: Whether to print training events.

        Returns:
            The completed FineTuningJob object.
        """
        terminal_states = {"succeeded", "failed", "cancelled"}
        seen_events: set[str] = set()

        logger.info("Monitoring job %s (polling every %ds)...", job_id, poll_interval)

        while True:
            job = self.retrieve_job(job_id)
            logger.info("Job %s status: %s", job.id, job.status)

            if show_events:
                events = self.list_events(job_id, limit=50)
                for event in reversed(events):
                    event_key = f"{event.created_at}_{event.message}"
                    if event_key not in seen_events:
                        seen_events.add(event_key)
                        logger.info("  [event] %s", event.message)

            if job.status in terminal_states:
                if job.status == "succeeded":
                    logger.info("Job completed! Fine-tuned model: %s",
                                job.fine_tuned_model)
                elif job.status == "failed":
                    logger.error("Job failed. Error: %s", getattr(job, "error", "unknown"))
                else:
                    logger.warning("Job was cancelled.")
                return job

            time.sleep(poll_interval)

    def get_fine_tuned_model(self, job_id: str) -> Optional[str]:
        """
        Get the fine-tuned model name from a completed job.

        Args:
            job_id: The fine-tuning job ID.

        Returns:
            The fine-tuned model ID string, or None if the job hasn't completed.
        """
        job = self.retrieve_job(job_id)
        return job.fine_tuned_model
