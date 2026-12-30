import tempfile
import unittest
from pathlib import Path
import numpy as np
import tifffile

from wsi import Slide, tumor_mask
from model import transform, CONDITIONS
from benchmark import dice, auc


class Tests(unittest.TestCase):
    def test_tile_region_across_boundaries(self):
        image=np.random.default_rng(42).integers(0,256,(640,640,3),dtype=np.uint8)
        with tempfile.TemporaryDirectory(dir=".") as d:
            p=Path(d)/"test.tif"
            tifffile.imwrite(p,image,tile=(128,128),photometric="rgb")
            with Slide(p) as slide:
                np.testing.assert_array_equal(slide.region(97,113,224),image[113:337,97:321])

    def test_mask_exclusion(self):
        mask=tumor_mask([(True,[(0,0),(99,0),(99,99),(0,99)]),(False,[(10,10),(19,10),(19,19),(10,19)])],0,0,100)
        self.assertEqual(mask.sum(),9900)

    def test_metrics(self):
        self.assertEqual(dice(np.array([True,False]),np.array([True,False])),1)
        self.assertEqual(auc(np.array([1,0]),np.array([.8,.2])),1)
        self.assertIsNone(auc(np.array([1]),np.array([.8])))

    def test_transform_shapes(self):
        a=np.full((224,224,3),175,dtype=np.uint8)
        for condition in CONDITIONS:
            source=np.full((448,448,3),175,dtype=np.uint8) if condition=="double_field" else a
            self.assertEqual(transform(source,condition).shape,a.shape)

if __name__=="__main__":unittest.main()
