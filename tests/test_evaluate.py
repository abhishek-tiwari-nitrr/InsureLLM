import pytest

import insurellm.evaluate as ev
from insurellm.prompts import REFUSAL


@pytest.mark.parametrize(
    "answer, keywords, expected",
    [
        # wrong answers that substring matching used to pass
        ("A co-payment of 25% applies to every claim [2].", ["5%"], 0.0),
        ("The waiting period is 450 days.", ["45", "accident"], 0.0),
        ("Cataract is covered up to 15% or Rs 4,00,000 [1].", ["25%", "40000"], 0.0),
        ("The co-payment is 5.5% of each claim.", ["5"], 0.0),
        # right answers written in other formats
        ("Contents up to 20% of the sum insured, max Rs 10,00,000 [3].", ["20%", "10 lakh"], 1.0),
        ("Contents up to ₹10 lakh.", ["10,00,000"], 1.0),
        ("Room rent up to INR 5,000 per day.", ["5000"], 1.0),
        ("Up to 75% of the IDV is payable.", ["75%", "IDV"], 1.0),
        # words that contain "rs" must survive the currency handling
        ("Benefits are paid for 2 years and then stop.", ["2 years"], 1.0),
        ("Claims must be filed within 24 hours of admission.", ["24 hours"], 1.0),
    ],
)
def test_keyword_recall(answer, keywords, expected):
    assert ev.keyword_recall(answer, keywords) == expected


class _FixedLLM:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, system, user):
        return self.reply


def test_unanswerable_items_score_refusals(monkeypatch):
    items = [
        {"question": "What is the co-payment?", "keywords": ["5%"]},
        {"question": "Does it cover space travel?", "answerable": False},
    ]
    monkeypatch.setattr(ev, "load_eval", lambda: items)
    refuses = ev.qa_eval(_FixedLLM(REFUSAL), None, k=3)
    assert (refuses["refusals"], refuses["correct_refusals"], refuses["unanswerable"]) == (1, 1, 1)
    assert refuses["keyword_recall"] == 0.0
    answers = ev.qa_eval(_FixedLLM("A co-payment of 5% applies."), None, k=3)
    assert (answers["keyword_recall"], answers["correct_refusals"]) == (1.0, 0)
