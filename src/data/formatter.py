"""
Training data formatting utilities.

Helpers for creating properly formatted JSONL training files
from various input sources.
"""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def format_chat_training_example(
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    """
    Format a single chat training example.

    Args:
        messages: List of message dicts with 'role' and 'content' keys.
            Must include at least one user and one assistant message.

    Returns:
        A dict in the format {"messages": [...]}.

    Example:
        >>> format_chat_training_example([
        ...     {"role": "system", "content": "You are a helpful assistant."},
        ...     {"role": "user", "content": "What is 2+2?"},
        ...     {"role": "assistant", "content": "4"},
        ... ])
        {'messages': [{'role': 'system', 'content': 'You are a helpful assistant.'}, ...]}
    """
    return {"messages": messages}


def create_training_file(
    examples: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """
    Write training examples to a JSONL file.

    Args:
        examples: List of training examples, each a dict with a 'messages' key.
        output_path: Path for the output JSONL file.

    Returns:
        Path to the written file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

    logger.info("Wrote %d training examples to %s", len(examples), output_path)
    return output_path
