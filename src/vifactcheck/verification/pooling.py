import torch
from torch.nn import functional as F


def aggregate(logits, scores=None):
    if logits.ndim != 2 or logits.shape[0] == 0:
        raise ValueError("At least one sentence prediction is required")
    if scores is None:
        log_weights = torch.full(
            (logits.shape[0],),
            -torch.log(torch.tensor(float(logits.shape[0]))).item(),
            device=logits.device,
        )
    else:
        log_weights = F.log_softmax(scores.float(), dim=0)
    log_probabilities = torch.logsumexp(
        log_weights[:, None] + F.log_softmax(logits.float(), dim=-1), dim=0
    )
    return log_probabilities, log_weights.exp()
