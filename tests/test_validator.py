"""Tests for training data validation."""

import json
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.validator import validate_training_file


def _write_jsonl(examples: list[dict], path: Path) -> None:
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")


def test_valid_training_data():
    """A well-formed file should pass validation."""
    examples = [
        {"messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]},
        {"messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What is 1+1?"},
            {"role": "assistant", "content": "2"},
        ]},
    ]
    with tempfile.NamedTemporaryFile(suffix=".jsonl", mode="w", delete=False) as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
        path = f.name

    result = validate_training_file(path)
    assert result.is_valid
    assert result.total_examples == 2
    assert len(result.errors) == 0


def test_missing_messages_field():
    """An example without 'messages' should produce an error."""
    examples = [{"prompt": "hello", "completion": "world"}]
    with tempfile.NamedTemporaryFile(suffix=".jsonl", mode="w", delete=False) as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
        path = f.name

    result = validate_training_file(path)
    assert not result.is_valid
    assert any("Missing 'messages'" in e.message for e in result.errors)


def test_missing_assistant_message():
    """An example without an assistant message should produce an error."""
    examples = [
        {"messages": [
            {"role": "user", "content": "Hello"},
            {"role": "user", "content": "Are you there?"},
        ]}
    ]
    with tempfile.NamedTemporaryFile(suffix=".jsonl", mode="w", delete=False) as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
        path = f.name

    result = validate_training_file(path)
    assert not result.is_valid
    assert any("assistant" in e.message for e in result.errors)


def test_invalid_json():
    """Malformed JSON should produce an error."""
    with tempfile.NamedTemporaryFile(suffix=".jsonl", mode="w", delete=False) as f:
        f.write("not valid json\n")
        path = f.name

    result = validate_training_file(path)
    assert not result.is_valid
    assert any("Invalid JSON" in e.message for e in result.errors)


def test_empty_file():
    """An empty file should produce an error."""
    with tempfile.NamedTemporaryFile(suffix=".jsonl", mode="w", delete=False) as f:
        path = f.name

    result = validate_training_file(path)
    assert not result.is_valid


def test_invalid_role():
    """A message with an invalid role should produce an error."""
    examples = [
        {"messages": [
            {"role": "user", "content": "Hello"},
            {"role": "bot", "content": "Hi"},
        ]}
    ]
    with tempfile.NamedTemporaryFile(suffix=".jsonl", mode="w", delete=False) as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
        path = f.name

    result = validate_training_file(path)
    assert not result.is_valid
    assert any("invalid role" in e.message for e in result.errors)


def test_few_examples_warning():
    """A file with fewer than 10 examples should produce a warning."""
    examples = [
        {"messages": [
            {"role": "user", "content": f"Question {i}"},
            {"role": "assistant", "content": f"Answer {i}"},
        ]}
        for i in range(5)
    ]
    with tempfile.NamedTemporaryFile(suffix=".jsonl", mode="w", delete=False) as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
        path = f.name

    result = validate_training_file(path)
    assert result.is_valid  # Warnings don't make it invalid
    assert len(result.warnings) > 0


if __name__ == "__main__":
    test_valid_training_data()
    test_missing_messages_field()
    test_missing_assistant_message()
    test_invalid_json()
    test_empty_file()
    test_invalid_role()
    test_few_examples_warning()
    print("All tests passed!")
