from qeval.scoring.retrieval import score_retrieval


def test_all_targets_found() -> None:
    score = score_retrieval("the passkey is QX-4471 as stated", ["QX-4471"])
    assert score.all_found
    assert score.missing == []


def test_missing_target_detected() -> None:
    score = score_retrieval("no useful information here", ["QX-4471"])
    assert not score.all_found
    assert score.missing == ["QX-4471"]


def test_case_insensitive_match() -> None:
    score = score_retrieval("PASSKEY: qx-4471", ["QX-4471"])
    assert score.all_found


def test_multiple_targets_partial_found() -> None:
    score = score_retrieval("only fact A is here", ["fact A", "fact B"])
    assert score.found_count == 1
    assert score.expected_count == 2
    assert not score.all_found
