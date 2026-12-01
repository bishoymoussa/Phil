import json, random
from phil.data.generate import *  # noqa: F401,F403
from phil.models.sim_agent import sft_row, short_spec, sig4
from phil.models.agent import run_sim_safe


def _ex():
    spec = {"dim": 1, "dt": 0.1, "horizon": 3, "objects": [{"id": "o0", "mass": 1.1943384531960073, "position": [-0.15744082547453253],
            "velocity": [-7.703236448191064], "force": [12.306418155940278]}], "walls": None, "collisions": False, "gravity": None,
            "restitution": 1.0, "tags": {}}
    return {"id": "a", "task_type": "T1", "gold_spec": spec, "text": "t",
            "gold_answer": {"objects": [{"id": "o0", "position": [-2.1593], "velocity": [-4.612]}]}}


def test_short_spec_runs_and_matches_gold():
    ok, res, err = run_sim_safe(json.dumps(short_spec(_ex())))
    assert ok, err
    assert abs(res["objects"][0]["position"][0] + 2.1593) < 0.01


def test_same_system_prompt_for_both_row_types():
    a, b = sft_row(_ex(), True), sft_row(_ex(), False)
    assert len(a) == 2 and len(b) == 1
    assert a[0]["messages"][:2] == b[0]["messages"][:2]
    assert a[0]["messages"][-1]["content"].startswith("<sim>")  # the call is a last turn
    assert sig4(True) is True


def test_extract_keeps_fences_inside_strings():
    from phil.astra.v2 import extract

    r = 'text\n```python\nx = ["```", "json"]\nprint(x)\n```'
    assert extract(r) == 'x = ["```", "json"]\nprint(x)\n'


def test_scorer_survives_malformed_reply():
    from phil.eval.eval import score_example

    for bad in ('{"objects":[{"id":"o0","velocity":[1]}]}', '{"objects":[{"id":"o0","position":["x"],"velocity":[1]}]}', "nonsense"):
        assert score_example(_ex(), {"final_answer": bad})["correct"] is False
