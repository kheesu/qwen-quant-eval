from grading.report import class_summary


def test_average_uses_every_score():
    summary = class_summary([80, 90, 100])
    assert summary["average"] == 90.0


def test_grade_follows_the_average():
    assert class_summary([80, 90, 100])["grade"] == "A"


def test_best_score():
    assert class_summary([70, 85])["best"] == 85
