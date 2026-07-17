from qeval.judges.pairwise import PairwiseVerdict, build_reversal_pair, check_order_consistency


def test_reversal_pair_swaps_slots() -> None:
    normal, reversed_trial = build_reversal_pair(
        "t1", "cand-a", "text A", "cand-b", "text B", seed=1
    )
    assert normal.slot_a_source_id == reversed_trial.slot_b_source_id
    assert normal.slot_b_source_id == reversed_trial.slot_a_source_id
    assert reversed_trial.is_reversal


def test_reversal_pair_never_leaks_source_id_into_text() -> None:
    normal, reversed_trial = build_reversal_pair(
        "t1", "cand-a", "text A", "cand-b", "text B", seed=1
    )
    for trial in (normal, reversed_trial):
        assert "cand-a" not in trial.text_a
        assert "cand-b" not in trial.text_b


def test_consistent_when_same_candidate_wins_both_orderings() -> None:
    normal, reversed_trial = build_reversal_pair("t1", "cand-a", "A", "cand-b", "B", seed=1)
    # Whichever slot cand-a landed in for `normal`, make it win there, and
    # make it win in reversed_trial's slot too.
    normal_winner_slot = "A" if normal.slot_a_source_id == "cand-a" else "B"
    reversed_winner_slot = "A" if reversed_trial.slot_a_source_id == "cand-a" else "B"
    v_normal = PairwiseVerdict(winner=normal_winner_slot)
    v_reversed = PairwiseVerdict(winner=reversed_winner_slot)
    assert check_order_consistency(normal, v_normal, reversed_trial, v_reversed)


def test_inconsistent_when_different_candidate_wins_each_ordering() -> None:
    normal, reversed_trial = build_reversal_pair("t1", "cand-a", "A", "cand-b", "B", seed=1)
    v_normal = PairwiseVerdict(winner="A")
    v_reversed = PairwiseVerdict(winner="A")  # slot A now holds the OTHER candidate
    consistent = check_order_consistency(normal, v_normal, reversed_trial, v_reversed)
    assert not consistent


def test_ties_on_both_sides_are_consistent() -> None:
    normal, reversed_trial = build_reversal_pair("t1", "cand-a", "A", "cand-b", "B", seed=1)
    v_normal = PairwiseVerdict(winner="tie")
    v_reversed = PairwiseVerdict(winner="tie")
    assert check_order_consistency(normal, v_normal, reversed_trial, v_reversed)
