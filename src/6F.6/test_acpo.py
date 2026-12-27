import unittest
import numpy as np
from acpo import evaluate,search,objective
class Tests(unittest.TestCase):
 def setUp(self):
  rng=np.random.default_rng(7); self.L=rng.normal(size=(100,1))-np.arange(4); self.y=1+(self.L>0).sum(1); self.g=np.ones(100)
 def test_search(self):
  a,b=evaluate(self.L,self.y,self.g,np.zeros(4))
  for mode in range(3):
   t=search(self.L,self.y,self.g,mode); x,z=evaluate(self.L,self.y,self.g,t); self.assertGreaterEqual(objective(x,z,self.y,a,b,mode),0)
 def test_order(self):
  with self.assertRaises(ValueError): evaluate(self.L,self.y,self.g,np.arange(4)*2)
 def test_baseline(self):
  a,b=evaluate(self.L,self.y,self.g,np.zeros(4)); self.assertEqual(objective(a,b,self.y,a,b,1),0)
 def test_constraint(self):
  a,b=evaluate(self.L,self.y,self.g,np.zeros(4)); self.assertEqual(objective(~a,b,self.y,a,b,0),-np.inf)
