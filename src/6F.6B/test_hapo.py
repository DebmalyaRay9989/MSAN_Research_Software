import unittest,numpy as np
from hapo import *
class Tests(unittest.TestCase):
 def test_pareto(self): self.assertEqual(pareto([[1,0],[0,1],[0,0]]).tolist(),[True,True,False])
 def test_constraints(self): self.assertTrue(feasible(np.zeros(7))); self.assertFalse(feasible(np.array([0,0,0,0,0,-.01,0])))
 def test_fit(self):
  L=np.tile([2.,1.,-1.,-2.],(20,1)); y=np.full(20,3); g=np.ones(20)
  for m in range(6):
   t=fit(L,y,g,m); self.assertTrue(np.isfinite(t).all()); self.assertTrue(np.all(np.diff(L+t,axis=1)<0))
