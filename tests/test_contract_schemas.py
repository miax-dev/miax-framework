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
