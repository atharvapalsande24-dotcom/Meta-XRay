import unittest

from app.services.open_set import classify_confidence


class ConfidenceBaselineTests(unittest.TestCase):
    def test_confidence_below_threshold_is_potential_unknown(self):
        self.assertEqual(classify_confidence(0.249, 0.25), "POTENTIAL UNKNOWN")

    def test_confidence_at_threshold_is_known(self):
        self.assertEqual(classify_confidence(0.25, 0.25), "KNOWN")
