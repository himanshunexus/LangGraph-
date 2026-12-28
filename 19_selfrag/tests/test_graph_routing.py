import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nodes import route_after_decision, route_after_support, route_after_usefulness

def test_decision_routes_to_retrieval_or_direct():
    assert route_after_decision({"need_retrieval": True}) == "retrieve"
    assert route_after_decision({"need_retrieval": False}) == "generate_direct"

def test_support_retries_then_terminates_at_cap():
    assert route_after_support({"is_sup":"partially_supported", "rewrite_tries":0}) == "revise_answer"
    assert route_after_support({"is_sup":"no_support", "rewrite_tries":4}) == "revise_answer"
    assert route_after_support({"is_sup":"no_support", "rewrite_tries":5}) == "no_answer_found"

def test_usefulness_rewrites_then_terminates_at_cap():
    assert route_after_usefulness({"is_use":"not_useful", "rewrite_tries":1}) == "rewrite_query"
    assert route_after_usefulness({"is_use":"not_useful", "rewrite_tries":5}) == "no_answer_found"
    assert route_after_usefulness({"is_use":"useful", "rewrite_tries":5}) == "end"
