from nested import depth, flatten


def test_flat_list_is_unchanged():
    assert flatten([1, 2, 3]) == [1, 2, 3]


def test_nested_lists():
    assert flatten([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]


def test_tuples_are_descended_into():
    assert flatten([1, (2, 3)]) == [1, 2, 3]


def test_strings_are_scalars():
    assert flatten(["ab", ["cd"]]) == ["ab", "cd"]


def test_empty():
    assert flatten([]) == []


def test_depth_still_works():
    assert depth([1, [2, [3]]]) == 3
