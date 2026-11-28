"""Smoke tests for the installed Python/C++ package."""

import unittest
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path


class PackageInstallationTests(unittest.TestCase):
    def test_package_import(self) -> None:
        package = import_module("gen_crowds")
        self.assertEqual(package.__name__, "gen_crowds")

    def test_compiled_core_extension_loaded(self) -> None:
        core = import_module("gen_crowds._core")
        self.assertIsNotNone(core.__file__)
        self.assertIn(Path(core.__file__).suffix, {".so", ".pyd"})

    def test_distribution_metadata(self) -> None:
        metadata = distribution("gen-crowds").metadata
        self.assertEqual(metadata["Name"], "gen-crowds")
