#!/usr/bin/env python3
"""
Test a fine-tuned model with sample prompts.

Sends chat completion requests to a fine-tuned model and displays
the responses, useful for verifying training quality.

Usage:
    python scripts/test_model.py <model_id> --prompt "Your question here"
    python scripts/test_model.py <model_id> --system "You are a helpful assistant" --prompt "Hello"
    python scripts/test_model.py --list
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.inference import run_inference
from src.models.lifecycle import delete_model, list_fine_tuned_models
from src.utils.client import create_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test a fine-tuned model with sample prompts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "model",
        nargs="?",
        help="Fine-tuned model ID (e.g., ft:gpt-4o-mini:org:suffix:id).",
    )
    parser.add_argument(
        "--prompt", "-p",
        help="User message to send to the model.",
    )
    parser.add_argument(
        "--system", "-s",
        help="System message for the conversation.",
    )
    parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=1.0,
        help="Sampling temperature (default: 1.0).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum tokens in the response.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all fine-tuned models.",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Delete the specified model.",
    )
    parser.add_argument(
        "--api-key",
        help="OpenAI API key (defaults to OPENAI_API_KEY env var).",
    )
    args = parser.parse_args()

    client = create_client(api_key=args.api_key)

    if args.list:
        models = list_fine_tuned_models(client)
        if models:
            print("\nFine-tuned models:")
            for m in models:
                print(f"  {m}")
        else:
            print("\nNo fine-tuned models found.")
        return

    if not args.model:
        parser.error("Please provide a model ID or use --list.")

    if args.delete:
        delete_model(client, args.model)
        print(f"Model {args.model} deleted.")
        return

    if not args.prompt:
        parser.error("Please provide a --prompt to test the model.")

    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})

    completion = run_inference(
        client=client,
        model=args.model,
        messages=messages,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    content = completion.choices[0].message.content
    print(f"\nModel: {args.model}")
    print(f"Response:\n{content}")


if __name__ == "__main__":
    main()
