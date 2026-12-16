import importlib.util
import pathlib
import sys

import polars as pl
import pytest

TOOLS = pathlib.Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fix_negative_years_accepts_user_idx_and_user_index():
    fix = load("fix_neg_years")
    interactions = pl.DataFrame(
        {
            "user_index": [0, 0, 1],
            "problem_index": [10, 11, 12],
            "experience_years": [-0.5, 1.0, 2.0],
        }
    )
    for col in ["user_idx", "user_index"]:
        users = pl.DataFrame(
            {"handle": ["a", "b"], col: [0, 1], "registration_time_seconds": [1_000_000, 1_000_000]}
        )
        out = fix.fix_negative_years(users, interactions)
        assert (out["experience_years"] >= 0).all()
        assert out.height == 3


def test_fix_negative_years_rejects_unknown_user():
    fix = load("fix_neg_years")
    users = pl.DataFrame({"handle": ["a"], "user_index": [0], "registration_time_seconds": [0]})
    interactions = pl.DataFrame({"user_index": [99], "experience_years": [1.0]})
    with pytest.raises(ValueError):
        fix.fix_negative_years(users, interactions)


def test_upload_prepare_splits_uses_final_rating_and_disjoint_users():
    upload = load("upload_to_hf")
    df = pl.DataFrame(
        {
            "user_index": list(range(100)) * 3,
            "problem_index": list(range(300)),
            "final_rating": [1200] * 150 + [None] * 150,
        }
    )
    train, test = upload.prepare_splits(df)
    assert "has_rating" in train.columns
    assert train["has_rating"].sum() + test["has_rating"].sum() == 150
    assert not (set(train["user_index"].to_list()) & set(test["user_index"].to_list()))
    assert train.height + test.height == 300


def test_cf_api_failed_status_not_retried(monkeypatch):
    cf_api = load("cf_api")
    calls = {"n": 0}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"status": "FAILED", "comment": "handle not found"}

    def fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        return FakeResponse()

    api = cf_api.CodeForcesAPI(rate_limit=0)
    monkeypatch.setattr(api.session, "get", fake_get)
    with pytest.raises(cf_api.CodeforcesAPIError):
        api.request("user.info", {"handle": "nope"}, retry=3)
    assert calls["n"] == 1


def test_cf_api_signed_params(monkeypatch):
    cf_api = load("cf_api")
    captured = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"status": "OK", "result": [1]}

    def fake_get(url, params=None, timeout=None):
        captured.update(params)
        return FakeResponse()

    api = cf_api.CodeForcesAPI(api_key="key", api_secret="secret", rate_limit=0)
    monkeypatch.setattr(api.session, "get", fake_get)
    assert api.request("user.info", {"handles": "a b"}, requires_auth=True) == [1]
    assert captured["apiKey"] == "key"
    assert len(captured["apiSig"]) == 6 + 128
