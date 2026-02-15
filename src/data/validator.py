"""
Training data validation for fine-tuning datasets.

Validates JSONL files to ensure they conform to the OpenAI fine-tuning format
before uploading. Catches common issues like missing fields, empty messages,
and invalid roles.
"""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ValidationError:
    """Represents a single validation issue found in training data."""

    def __init__(self, line: int, message: str, severity: str = "error") -> None:
        self.line = line
        self.message = message
        self.severity = severity  # "error" or "warning"

    def __str__(self) -> str:
        return f"Line {self.line} [{self.severity}]: {self.message}"


class ValidationResult:
    """Aggregated result of training data validation."""

    def __init__(self) -> None:
        self.errors: list[ValidationError] = []
        self.warnings: list[ValidationError] = []
        self.total_examples: int = 0

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    def add_error(self, line: int, message: str) -> None:
        self.errors.append(ValidationError(line, message, "error"))

    def add_warning(self, line: int, message: str) -> None:
        self.warnings.append(ValidationError(line, message, "warning"))

    def summary(self) -> str:
        lines = [f"Validated {self.total_examples} examples."]
        if self.is_valid:
            lines.append("No errors found.")
        else:
            lines.append(f"Found {len(self.errors)} error(s).")
        if self.warnings:
            lines.append(f"Found {len(self.warnings)} warning(s).")
        return "\n".join(lines)


VALID_ROLES = {"system", "user", "assistant", "tool", "function", "developer"}


def _validate_message(message: Any, line: int, msg_idx: int, result: ValidationResult) -> None:
    """Validate a single message object within a training example."""
    if not isinstance(message, dict):
        result.add_error(line, f"Message {msg_idx} is not a dict.")
        return

    if "role" not in message:
        result.add_error(line, f"Message {msg_idx} is missing 'role' field.")
        return

    role = message["role"]
    if role not in VALID_ROLES:
        result.add_error(line, f"Message {msg_idx} has invalid role '{role}'. "
                         f"Valid roles: {', '.join(sorted(VALID_ROLES))}")

    if "content" not in message and "tool_calls" not in message:
        result.add_error(line, f"Message {msg_idx} (role={role}) is missing 'content' field.")

    if "content" in message and message["content"] is not None:
        if not isinstance(message["content"], (str, list)):
            result.add_error(line, f"Message {msg_idx} 'content' must be a string or array.")


def _validate_chat_example(example: dict[str, Any], line: int, result: ValidationResult) -> None:
    """Validate a single chat-format training example."""
    if "messages" not in example:
        result.add_error(line, "Missing 'messages' field.")
        return

    messages = example["messages"]
    if not isinstance(messages, list):
        result.add_error(line, "'messages' must be an array.")
        return

    if len(messages) < 2:
        result.add_error(line, "Must have at least 2 messages (a user and assistant pair).")
        return

    for idx, msg in enumerate(messages):
        _validate_message(msg, line, idx, result)

    # Check that there's at least one assistant message (the training target)
    roles = [m.get("role") for m in messages if isinstance(m, dict)]
    if "assistant" not in roles:
        result.add_error(line, "Must contain at least one 'assistant' message as the training target.")

    # Warn if no user message
    if "user" not in roles:
        result.add_warning(line, "No 'user' message found. Typically training examples include user messages.")


def validate_training_file(file_path: str | Path) -> ValidationResult:
    """
    Validate a JSONL training data file for OpenAI fine-tuning.

    Checks each line for:
    - Valid JSON
    - Required 'messages' field with proper structure
    - Valid message roles
    - At least one assistant message per example

    Args:
        file_path: Path to the JSONL training data file.

    Returns:
        ValidationResult with errors, warnings, and summary.
    """
    file_path = Path(file_path)
    result = ValidationResult()

    if not file_path.exists():
        result.add_error(0, f"File not found: {file_path}")
        return result

    if not file_path.suffix == ".jsonl":
        result.add_warning(0, f"Expected .jsonl extension, got '{file_path.suffix}'.")

    logger.info("Validating training data: %s", file_path)

    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            result.total_examples += 1

            try:
                example = json.loads(line)
            except json.JSONDecodeError as e:
                result.add_error(line_num, f"Invalid JSON: {e}")
                continue

            if not isinstance(example, dict):
                result.add_error(line_num, "Each line must be a JSON object.")
                continue

            _validate_chat_example(example, line_num, result)

    if result.total_examples == 0:
        result.add_error(0, "File is empty or contains no valid examples.")
    elif result.total_examples < 10:
        result.add_warning(0, f"Only {result.total_examples} examples found. "
                           "OpenAI recommends at least 10 examples (ideally 50-100+).")

    logger.info("Validation complete: %s", result.summary())
    return result
