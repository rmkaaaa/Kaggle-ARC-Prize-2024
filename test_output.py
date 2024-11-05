import unittest
from check_output import validate

class Checks(unittest.TestCase):
    def test_attempts(self):
        ok = dict(attempt_1=[[1]],attempt_2=[[0]])
        validate({'a':[ok]},{'a':1})
        for bad in [{}, {'a':[]},{'a':[{}]}]+[{'a':[dict(ok,attempt_2=x)]} for x in ([[10]],[],[[1.5]],[[0]*31])]:
            with self.assertRaises(ValueError):
                validate(bad,{'a':1})
