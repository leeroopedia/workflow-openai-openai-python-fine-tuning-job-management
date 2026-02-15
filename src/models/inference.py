"""
Inference using fine-tuned models.

Run chat completions against a fine-tuned model to verify
that training produced the expected behavior.
"""

import logging
from typing import Optional

from openai import OpenAI
from openai.types.chat import ChatCompletion

logger = logging.getLogger(__name__)


def run_inference(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 1.0,
    max_tokens: Optional[int] = None,
) -> ChatCompletion:
    """
    Run a chat completion request using a fine-tuned model.

    Args:
        client: An initialized OpenAI client.
        model: The fine-tuned model ID (e.g., "ft:gpt-4o-mini:org:suffix:id").
        messages: List of message dicts with 'role' and 'content' keys.
        temperature: Sampling temperature (0-2).
        max_tokens: Maximum tokens in the response.

    Returns:
        The ChatCompletion response object.
    """
    logger.info("Running inference with model=%s", model)

    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        kwargs["max_completion_tokens"] = max_tokens

    completion = client.chat.completions.create(**kwargs)

    content = completion.choices[0].message.content
    usage = completion.usage
    logger.info("Response: %s", content[:200] if content else "(empty)")
    if usage:
        logger.info("Tokens used: prompt=%d, completion=%d, total=%d",
                     usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)

    return completion
