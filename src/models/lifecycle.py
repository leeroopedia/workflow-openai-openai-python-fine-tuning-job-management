"""
Fine-tuned model lifecycle management.

List and delete fine-tuned models through the OpenAI Models API.
"""

import logging

from openai import OpenAI

logger = logging.getLogger(__name__)


def list_fine_tuned_models(client: OpenAI) -> list[str]:
    """
    List all fine-tuned models owned by the user's organization.

    Filters the full model list to only include models whose IDs
    start with the "ft:" prefix.

    Args:
        client: An initialized OpenAI client.

    Returns:
        List of fine-tuned model ID strings.
    """
    models = client.models.list()
    ft_models = [m.id for m in models if m.id.startswith("ft:")]
    logger.info("Found %d fine-tuned model(s).", len(ft_models))
    return ft_models


def delete_model(client: OpenAI, model_id: str) -> bool:
    """
    Delete a fine-tuned model.

    Requires the Owner role in the organization.

    Args:
        client: An initialized OpenAI client.
        model_id: The fine-tuned model ID to delete.

    Returns:
        True if the model was successfully deleted.
    """
    logger.info("Deleting model: %s", model_id)
    result = client.models.delete(model_id)
    logger.info("Model %s deleted: %s", model_id, result.deleted)
    return result.deleted
