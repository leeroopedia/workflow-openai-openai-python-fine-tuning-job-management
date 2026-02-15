"""
OpenAI client initialization.

Creates a configured OpenAI client using environment variables
or explicit parameters.
"""

import logging
from typing import Optional

from openai import OpenAI

logger = logging.getLogger(__name__)


def create_client(
    api_key: Optional[str] = None,
    organization: Optional[str] = None,
    project: Optional[str] = None,
    base_url: Optional[str] = None,
    max_retries: int = 2,
) -> OpenAI:
    """
    Create an OpenAI client.

    If api_key is not provided, the client reads from the
    OPENAI_API_KEY environment variable.

    Args:
        api_key: OpenAI API key. Falls back to OPENAI_API_KEY env var.
        organization: Organization ID. Falls back to OPENAI_ORG_ID env var.
        project: Project ID. Falls back to OPENAI_PROJECT_ID env var.
        base_url: Custom API base URL.
        max_retries: Maximum number of automatic retries on failure.

    Returns:
        A configured OpenAI client instance.
    """
    kwargs: dict = {"max_retries": max_retries}
    if api_key:
        kwargs["api_key"] = api_key
    if organization:
        kwargs["organization"] = organization
    if project:
        kwargs["project"] = project
    if base_url:
        kwargs["base_url"] = base_url

    client = OpenAI(**kwargs)
    logger.info("OpenAI client initialized.")
    return client
