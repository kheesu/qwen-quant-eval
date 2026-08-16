"""Student grade reporting."""

from grading.stats import highest, mean


def letter_grade(score):
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    return "F"


def class_summary(scores):
    return {
        "average": mean(scores),
        "best": highest(scores),
        "grade": letter_grade(mean(scores)),
    }
