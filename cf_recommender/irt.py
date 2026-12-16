"""IRT helpers shared by the notebooks (fixed versions of notebook code)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

HANDLED_VERDICTS = {
    "FAILED", "OK", "COMPILATION_ERROR", "RUNTIME_ERROR", "WRONG_ANSWER",
    "TIME_LIMIT_EXCEEDED", "MEMORY_LIMIT_EXCEEDED", "IDLENESS_LIMIT_EXCEEDED",
    "SECURITY_VIOLATED", "REJECTED",
}


class IRTModel(nn.Module):
    def __init__(self, num_users: int, num_items: int):
        super().__init__()
        self.theta = nn.Embedding(num_users, 1)
        self.beta = nn.Embedding(num_items, 1)
        self.alpha = nn.Embedding(num_items, 1)
        nn.init.normal_(self.theta.weight, std=0.1)
        nn.init.normal_(self.beta.weight, std=0.1)
        nn.init.ones_(self.alpha.weight)

    def forward(self, u, i):
        theta = self.theta(u).squeeze(-1)
        beta = self.beta(i).squeeze(-1)
        alpha = F.softplus(self.alpha(i)).squeeze(-1)
        return alpha * (theta - beta)


def interactions_from_submissions(submissions, problem_map: dict[str, int]):
    """Return (indices, labels, attempted) for known problems.

    Label is 1 only if the problem was actually solved (verdict OK).
    The original notebook used ``interactions.get(pid, 0) or 1``, which
    labelled every attempted problem as solved.
    """
    solved_by_pid: dict[str, bool] = {}
    for sub in submissions:
        problem = sub.get("problem") or {}
        if "contestId" not in problem:
            continue
        pid = f"{problem['contestId']}.{problem['index']}"
        if pid not in problem_map or sub.get("verdict") not in HANDLED_VERDICTS:
            continue
        solved_by_pid[pid] = solved_by_pid.get(pid, False) or sub["verdict"] == "OK"
    indices = torch.tensor([problem_map[p] for p in solved_by_pid], dtype=torch.long)
    labels = torch.tensor([float(s) for s in solved_by_pid.values()], dtype=torch.float32)
    attempted = set(indices.tolist())
    return indices, labels, attempted


def top_closest_to_difficulty(model, theta, attempted: set[int], target_prob: float, k: int = 5):
    """Problems (global indices, prob) whose solve prob is closest to target.

    The original notebook used positions into the unseen subset as global
    problem indices, returning the wrong problems (target 0.4 gave ~0.70).
    """
    if not 0.0 < target_prob < 1.0:
        raise ValueError("target_prob must be in (0, 1)")
    device = model.beta.weight.device
    num_problems = model.beta.num_embeddings
    unseen = torch.tensor(
        [i for i in range(num_problems) if i not in attempted], dtype=torch.long, device=device
    )
    if unseen.numel() == 0:
        return []
    k = min(k, unseen.numel())
    theta_t = torch.as_tensor(theta, dtype=torch.float32, device=device).reshape(())
    with torch.no_grad():
        alpha = F.softplus(model.alpha(unseen)).squeeze(-1)
        beta = model.beta(unseen).squeeze(-1)
        logits = alpha * (theta_t - beta)
        target_logit = torch.tensor(target_prob, dtype=torch.float32, device=device).logit()
        distances = (logits - target_logit).abs()
        _, pos = torch.topk(distances, k, largest=False)
        global_idx = unseen[pos]  # map subset positions back to global indices
        probs = torch.sigmoid(logits[pos])
    return [(int(i), float(p)) for i, p in zip(global_idx.cpu(), probs.cpu())]
