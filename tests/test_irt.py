import torch

from cf_recommender.irt import IRTModel, interactions_from_submissions, top_closest_to_difficulty


def sub(pid, verdict):
    contest, index = pid.split(".")
    return {"verdict": verdict, "problem": {"contestId": int(contest), "index": index}}


def test_labels_only_solved_is_one():
    """Regression: notebook labelled every attempted problem as solved."""
    problem_map = {"1.A": 0, "1.B": 1, "1.C": 2}
    subs = [sub("1.A", "WRONG_ANSWER"), sub("1.B", "OK"), sub("1.C", "WRONG_ANSWER"), sub("1.C", "OK")]
    indices, labels, attempted = interactions_from_submissions(subs, problem_map)
    by_index = dict(zip(indices.tolist(), labels.tolist()))
    assert by_index == {0: 0.0, 1: 1.0, 2: 1.0}
    assert attempted == {0, 1, 2}


def test_top_closest_returns_global_indices_and_target_prob():
    """Regression: notebook returned subset positions as problem ids
    (target 0.4 produced ~0.70 probabilities)."""
    torch.manual_seed(0)
    model = IRTModel(num_users=2, num_items=50)
    with torch.no_grad():
        model.beta.weight.copy_(torch.linspace(-3, 3, 50).unsqueeze(1))
        model.alpha.weight.fill_(0.5413)  # softplus ~= 1
    attempted = set(range(0, 50, 2))  # only odd indices unseen
    recs = top_closest_to_difficulty(model, theta=0.0, attempted=attempted, target_prob=0.4, k=3)
    assert recs
    for idx, prob in recs:
        assert idx % 2 == 1, "returned an attempted / wrong-index problem"
        assert abs(prob - 0.4) < 0.15
