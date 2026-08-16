"""Signup form handling.

The field checks below are written inline. They belong in a reusable
`forms.validators` module so other forms can use them.
"""


class SignupForm:
    def __init__(self, email, age):
        self.email = email
        self.age = age

    def errors(self):
        found = []
        if "@" not in self.email or self.email.startswith("@"):
            found.append("email is invalid")
        if not isinstance(self.age, int) or self.age < 13:
            found.append("age must be 13 or older")
        return found

    def is_valid(self):
        return not self.errors()
