"""JSON-validity evaluators: bare parse validity and JSON Schema validity."""

from __future__ import annotations

import orjson
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from qeval.evaluators.base import EvaluatorOutput
from qeval.schemas import Example, GenerationResponse


class JSONParseValidityEvaluator:
    evaluator_id = "json_parse_validity"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        if response.error is not None:
            return [
                EvaluatorOutput(
                    metric="json_parse_validity",
                    value=None,
                    unit="boolean",
                    metadata={"reason": "response_error", "error_type": response.error.type},
                )
            ]
        try:
            orjson.loads(response.text)
            valid = True
        except orjson.JSONDecodeError as exc:
            valid = False
            return [
                EvaluatorOutput(
                    metric="json_parse_validity",
                    value=0.0,
                    unit="boolean",
                    metadata={"parse_error": str(exc)},
                )
            ]
        return [
            EvaluatorOutput(
                metric="json_parse_validity", value=1.0 if valid else 0.0, unit="boolean"
            )
        ]


class JSONSchemaValidityEvaluator:
    evaluator_id = "json_schema_validity"
    version = "1"

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]:
        schema = example.expected.get("json_schema")
        if schema is None:
            return [
                EvaluatorOutput(
                    metric="json_schema_validity",
                    value=None,
                    unit="boolean",
                    metadata={"reason": "no_json_schema_in_expected"},
                )
            ]
        if response.error is not None:
            return [
                EvaluatorOutput(
                    metric="json_schema_validity",
                    value=None,
                    unit="boolean",
                    metadata={"reason": "response_error", "error_type": response.error.type},
                )
            ]
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            return [
                EvaluatorOutput(
                    metric="json_schema_validity",
                    value=None,
                    unit="boolean",
                    metadata={"reason": "invalid_schema_in_expected", "error": str(exc)},
                )
            ]
        try:
            instance = orjson.loads(response.text)
        except orjson.JSONDecodeError as exc:
            return [
                EvaluatorOutput(
                    metric="json_schema_validity",
                    value=0.0,
                    unit="boolean",
                    metadata={"reason": "not_valid_json", "parse_error": str(exc)},
                )
            ]
        validator = Draft202012Validator(schema)
        errors = sorted(validator.iter_errors(instance), key=str)
        valid = not errors
        metadata = {} if valid else {"schema_errors": [e.message for e in errors[:5]]}
        return [
            EvaluatorOutput(
                metric="json_schema_validity",
                value=1.0 if valid else 0.0,
                unit="boolean",
                metadata=metadata,
            )
        ]
