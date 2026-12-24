import torch
from torch import nn
from torch.nn import functional as F


class CandidateAttention(nn.Module):
    """Contextualize claim-conditioned candidate vectors within one article.

    No positional embeddings: reordering the candidate list reorders its scores
    equivalently. Original sentence IDs still resolve final ranking ties.
    """

    def __init__(self, hidden_size, config):
        super().__init__()
        if hidden_size % config.listwise_heads:
            raise ValueError("Reranker hidden size must be divisible by listwise_heads")
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=config.listwise_heads,
                    dim_feedforward=config.listwise_feedforward,
                    dropout=config.listwise_dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(config.listwise_layers)
            ]
        )

    def forward(self, candidates):
        if candidates.ndim != 2 or candidates.shape[0] == 0:
            raise ValueError("List-aware attention requires nonempty candidate vectors")
        hidden = candidates.unsqueeze(0)
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden.squeeze(0)


def stable_topk(scores, sentence_ids, k):
    # Sort a detached copy to enforce deterministic sentence-index tie breaking;
    # gather from the original tensor to retain gradients through selected scores.
    positions = sorted(
        range(len(sentence_ids)), key=lambda i: (-float(scores[i].detach()), sentence_ids[i])
    )
    return positions[:k], positions


def evidence_loss(scores, row, candidate_ids):
    if row["label"] == 2 or row["alignment"]["status"] != "valid":
        return None
    gold = set(row["alignment"]["gold_sentence_ids"])
    targets = torch.tensor([float(i in gold) for i in candidate_ids], device=scores.device)
    positives, negatives = targets.bool(), ~targets.bool()
    if not positives.any() or not negatives.any():
        return None
    losses = F.binary_cross_entropy_with_logits(scores.float(), targets, reduction="none")
    return (losses[positives].mean() + losses[negatives].mean()) * 0.5
