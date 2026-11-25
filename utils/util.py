import torch
import torch.nn.functional as F


def select_top_p_labels(
    similarity,
    top_p=0.9,
    temperature=1.0,
):
    """
    Args:
        similarity: [batch_size, num_classes]
        top_p: cumulative probability threshold
        temperature: controls probability sharpness

    Returns:
        labels_per_image: list of selected class-index tensors
        prediction_mask: [batch_size, num_classes] Boolean tensor
        probabilities: [batch_size, num_classes]
    """
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")

    if temperature <= 0:
        raise ValueError(
            "temperature must be greater than zero"
        )

    probabilities = F.softmax(
        similarity / temperature,
        dim=-1,
    )

    sorted_probabilities, sorted_indices = torch.sort(
        probabilities,
        dim=-1,
        descending=True,
    )

    cumulative_probabilities = torch.cumsum(
        sorted_probabilities,
        dim=-1,
    )

    # Keep the first class that crosses top_p.
    cumulative_before = (
        cumulative_probabilities
        - sorted_probabilities
    )

    sorted_keep_mask = cumulative_before < top_p

    prediction_mask = torch.zeros_like(
        similarity,
        dtype=torch.bool,
    )

    prediction_mask.scatter_(
        dim=1,
        index=sorted_indices,
        src=sorted_keep_mask,
    )

    labels_per_image = [
        torch.where(row)[0]
        for row in prediction_mask
    ]

    return (
        labels_per_image,
        prediction_mask,
        probabilities,
    )