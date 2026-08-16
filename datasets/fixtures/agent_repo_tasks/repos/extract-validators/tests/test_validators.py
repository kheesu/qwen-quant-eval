from forms.signup import SignupForm


def test_email_validator():
    # Imported inside the test on purpose: until the module is created this is
    # an ordinary test failure, not a collection error that stops the whole run.
    from forms.validators import is_valid_email

    assert is_valid_email("a@b.com") is True
    assert is_valid_email("nope") is False
    assert is_valid_email("@b.com") is False


def test_age_validator():
    from forms.validators import is_valid_age

    assert is_valid_age(13) is True
    assert is_valid_age(12) is False
    assert is_valid_age("30") is False


def test_form_still_reports_errors():
    assert SignupForm("a@b.com", 30).is_valid() is True
    assert SignupForm("nope", 30).errors() == ["email is invalid"]
