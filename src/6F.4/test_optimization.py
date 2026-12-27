import unittest,numpy as np
from optimization import evaluate,oracle
class Tests(unittest.TestCase):
 def test_shift(self):
    L=np.array([[.1,-.3,-.7,-1.1]]); y=np.array([2]); g=np.array([1.]); self.assertFalse(evaluate(L,y,g,0,.15)[1][0]); self.assertTrue(evaluate(L,y,g,.1,.15)[1][0])
 def test_oracle(self):
    q=oracle(np.array([.2,.1,np.nan]),np.array([.05,.05,.3]),np.ones(3,dtype=bool),.1); self.assertEqual(q['placement'].sum(),1); self.assertEqual(q['capacity'].sum(),1)
if __name__=='__main__':unittest.main()
