import json
from pathlib import Path
import unittest

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import ValidationError

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "docs" / "contracts"
SCHEMA_PATH = CONTRACTS / "package-catalog-v1.schema.json"
VALID_FIXTURE = CONTRACTS / "fixtures" / "package-catalog-v1.valid.json"
INVALID_FIXTURE = CONTRACTS / "fixtures" / "package-catalog-v1.invalid-traversal.json"


class PackageCatalogSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(cls.schema)
        cls.validator = Draft202012Validator(cls.schema, format_checker=FormatChecker())

    def test_valid_fixture_matches_schema(self):
        catalog = json.loads(VALID_FIXTURE.read_text(encoding="utf-8"))
        self.validator.validate(catalog)

    def test_traversal_fixture_does_not_match_schema(self):
        catalog = json.loads(INVALID_FIXTURE.read_text(encoding="utf-8"))
        with self.assertRaises(ValidationError):
            self.validator.validate(catalog)


class SupervisorControlSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        schema = json.loads((CONTRACTS / "supervisor-control-v1.schema.json").read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        cls.validator = Draft202012Validator(schema, format_checker=FormatChecker())
        cls.frames = [
            json.loads(line)
            for line in (CONTRACTS / "fixtures" / "supervisor-control-v1.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    def test_exchange_frames_match_schema(self):
        for frame in self.frames:
            with self.subTest(frame=frame):
                self.validator.validate(frame)

    def test_required_correlation_and_progress_bounds(self):
        status = next(frame for frame in self.frames if frame["type"] == "response")
        progress = next(frame for frame in self.frames if frame["type"] == "operation_progress")
        for frame in (dict(status, request_id=None), dict(progress, percentage=101)):
            with self.subTest(frame=frame), self.assertRaises(ValidationError):
                self.validator.validate(frame)
