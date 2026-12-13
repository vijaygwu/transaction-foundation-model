"""Vocabulary must be one-to-one: every token string gets its own id."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokenizer.financial_tokenizer import FinancialTabularTokenizer  # noqa: E402


def _vocab():
    return FinancialTabularTokenizer(
        merchant_hash_size=2000, category_hierarchy=True, temporal_encoding=True
    ).vocab


def test_ids_are_unique_and_contiguous():
    vocab = _vocab()
    ids = sorted(vocab.values())
    assert len(ids) == len(set(ids)), "two tokens share an id"
    assert ids == list(range(len(ids))), "ids have gaps"


def test_month_and_card_are_distinct():
    vocab = _vocab()
    assert vocab["MONTH_12"] != vocab["CARD_0"]
    assert vocab["MONTH_12"] == vocab["MONTH_01"] + 11
    assert vocab["CARD_0"] == vocab["MONTH_12"] + 1


if __name__ == "__main__":
    test_ids_are_unique_and_contiguous()
    test_month_and_card_are_distinct()
    print("ok")
