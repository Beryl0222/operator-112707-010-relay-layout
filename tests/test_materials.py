"""核对演练输入的交换格式、张量关系和访问方式。"""
import unittest

import numpy as np
from inspect_materials import read_materials


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.data, self.arrays = read_materials()

    def test_arrays_are_read_only_mapped(self):
        self.assertTrue(self.arrays)
        self.assertTrue(all(isinstance(array, np.memmap) and not array.flags.writeable
                            for array in self.arrays.values()))

    def test_related_observations_are_present(self):
        view = self.data['views']['A']
        self.assertLess(view['strides'][1],0)
        self.assertEqual(self.data['views']['C']['strides'][0],0)
        first,second = self.data['transfers'][:2]
        self.assertEqual(first['base'],self.data['views']['B']['base'])
        self.assertLess(second['base'],view['base'])
        self.assertGreater(np.prod(self.data['scale']['input_shape'])*2,self.data['scale']['budget'])

