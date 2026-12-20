import unittest

from summarize_predictions import score_conclusion


class ScoringContracts(unittest.TestCase):
    def test_descriptions_do_not_override_final_selection(self):
        task = 'test_surface_feature_distinction'
        reference = 'Object 1: soft. Object 2: hard. Conclusion: The second object.'
        generated = 'Object 1 is soft, object 2 is hard. Conclusion: The first object.'
        self.assertFalse(score_conclusion(task, generated, reference)['correct'])
        ambiguous = 'Conclusion: The first or second object.'
        self.assertTrue(score_conclusion(task, ambiguous, reference)['parse_failed'])

    def test_yes_and_no_are_ambiguous(self):
        task = 'test_surface_feature_distinction'
        self.assertTrue(score_conclusion(task, 'Conclusion: Yes, it is.', 'Conclusion: Yes.')['correct'])
        self.assertTrue(score_conclusion(task, 'Conclusion: Yes or no.', 'Conclusion: Yes.')['parse_failed'])

    def test_assignment_compares_labels_and_objects(self):
        task = 'test_object_sensation_correlation'
        reference = 'Conclusion: a) is a wire, b) is a key and c) is a tangerine.'
        equivalent = 'Conclusion: c) is tangerine, a) is wire and b) is key.'
        swapped = 'Conclusion: a) is key, b) is wire and c) is tangerine.'
        self.assertTrue(score_conclusion(task, equivalent, reference)['correct'])
        self.assertFalse(score_conclusion(task, swapped, reference)['correct'])


if __name__ == '__main__':
    unittest.main()
