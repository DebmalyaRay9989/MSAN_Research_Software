import unittest,numpy as np
from adaptive import evaluate,search
class Tests(unittest.TestCase):
 def test_baseline(self):
  L=np.array([[2,1,-1,-2],[-1,-2,-3,-4.]])
  a,b=evaluate(L,np.array([3,1]),np.ones(2),np.zeros(4)); self.assertTrue(a.all()); self.assertTrue(b.all())
 def test_search(self):
  L=np.array([[2,1,-1,-2],[-1,-2,-3,-4.]])
  t=search(L,np.array([3,1]),np.ones(2),0); self.assertTrue(evaluate(L,np.array([3,1]),np.ones(2),t)[0].all())
 def test_order(self):
  with self.assertRaises(ValueError):evaluate(np.array([[2,1,-1,-2]]),np.array([3]),np.ones(1),np.array([0,3,0,0]))
