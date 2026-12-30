import unittest

import numpy as np
import torch
from mil import GatedMIL,fit,score
from evaluate_mil import auc,balanced_accuracy
from evaluate_encoders import normalize


class Tests(unittest.TestCase):
    def test_attention_weights(self):
        torch.manual_seed(2)
        bag=torch.randn(16,12)
        model=GatedMIL(12,clam=False)
        model.eval()
        logits,weights,loss=model(bag)
        self.assertEqual(tuple(logits.shape),(2,))
        self.assertAlmostEqual(float(weights.detach().sum()),1.,places=5)
        self.assertIsNone(loss)
        permutation=torch.randperm(len(bag))
        torch.testing.assert_close(model(bag)[0],model(bag[permutation])[0])

    def test_clam_instance_gradient(self):
        bag=torch.randn(16,12)
        model=GatedMIL(12,clam=True)
        output,weights,instance=model(bag,torch.tensor(1))
        self.assertTrue(torch.isfinite(instance))
        instance.backward()
        self.assertIsNotNone(model.instance_classifiers[1].weight.grad)
        self.assertIsNone(model.instance_classifiers[0].weight.grad)

    def test_repeatable_fit(self):
        bags=[torch.ones(4,8),-torch.ones(4,8),torch.ones(4,8)*2,-torch.ones(4,8)*2]
        one,_=fit(bags,[0,1,0,1],42,True,epochs=2)
        two,_=fit(bags,[0,1,0,1],42,True,epochs=2)
        self.assertAlmostEqual(score(one,bags[0])[0],score(two,bags[0])[0],places=7)

    def test_metrics(self):
        y=np.array([0,1]);p=np.array([.2,.8])
        self.assertEqual(auc(y,p),1.)
        self.assertEqual(balanced_accuracy(y,p),1.)
        self.assertIsNone(auc(np.array([1]),np.array([.8])))
        np.testing.assert_allclose(normalize(np.array([[3.,4.]])),[[.6,.8]])

if __name__=="__main__":unittest.main()
