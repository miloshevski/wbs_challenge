import unittest
from scripts.build_dataset import frequency_class, ingredient_key


class IntegrationRules(unittest.TestCase):
    def test_boundaries(self):
        for value, expected in [('0', 1), ('0.0001', 2), ('0.001', 3), ('0.01', 4), ('0.1', 5)]:
            self.assertEqual(frequency_class(str(float(value)*100)+'%', value, value)[0], expected)

    def test_sider_labels_are_not_standard_frequency_classes(self):
        for label, lo, hi in [('common', '.01', '1'), ('rare', '0', '.001'), ('frequent', '.01', '1')]:
            self.assertIsNone(frequency_class(label, lo, hi)[0])
        self.assertIsNone(frequency_class('postmarketing', '0', '.001')[0])
        self.assertEqual(frequency_class('uncommon', '.001', '.01')[0], 3)
        self.assertEqual(frequency_class('very rare', '0', '.0001')[0], 1)

    def test_combinations_and_salts(self):
        self.assertEqual(ingredient_key('valsartan, amlodipine'), ingredient_key('Amlodipine + Valsartan'))
        self.assertNotEqual(ingredient_key('valsartan, amlodipine'), ingredient_key('valsartan'))
        self.assertNotEqual(ingredient_key('metoprolol tartrate'), ingredient_key('metoprolol'))


if __name__ == '__main__':
    unittest.main()
