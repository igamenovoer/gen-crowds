"""Unit checks for the compiled C++ core Python bindings."""

import unittest

import gen_crowds


class CoreBindingTests(unittest.TestCase):
    def test_core_version(self) -> None:
        self.assertEqual(gen_crowds.core_version(), "0.1.0")
        self.assertEqual(gen_crowds.__version__, "0.1.0")

    def test_cpp_standard_is_cpp20_or_newer(self) -> None:
        self.assertGreaterEqual(gen_crowds.cpp_standard(), 202002)
