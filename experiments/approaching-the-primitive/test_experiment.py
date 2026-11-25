import unittest
import numpy as np
from experiment import world, geo
import torch

class TestWorld(unittest.TestCase):
    def test_splits(self):
        (train, held, long),pos=world(32,0)
        pairs=lambda t:set(map(tuple,t[:,:2].tolist()))
        self.assertFalse(pairs(train)&pairs(held))
        self.assertFalse(set(train[:,1].tolist())&set(long[:,1].tolist()))
        self.assertEqual(len(train),224)
        self.assertEqual(len(held),96)
        self.assertEqual(len(long),320)
        for data in (train,held,long):
            s,a,y=data.T.numpy()
            np.testing.assert_array_equal((pos[s]+a)%32,pos[y])
    def test_windings(self):
        n=32; x=np.arange(n)
        for k in [1,3,10,21,23,26]:
            phase=2*np.pi*k*x/n
            z=np.exp(1j*phase)
            for a in [-12,-1,1,7,12]:
                np.testing.assert_allclose(z[(x+a)%n], z*np.exp(2j*np.pi*k*a/n),atol=1e-12)
            self.assertEqual(len(set((k*x)%n)),n//np.gcd(k,n))
            if np.gcd(k,n)==1:
                np.testing.assert_array_equal((pow(k,-1,n)*(k*x%n))%n,x)
        true=torch.tensor(np.stack([np.cos(2*np.pi*x/n),np.sin(2*np.pi*x/n)],axis=1))
        warped=torch.tensor(np.stack([np.cos(6*np.pi*x/n),np.sin(6*np.pi*x/n)],axis=1))
        self.assertLess(geo(true,x)[0],1e-8)
        self.assertGreater(geo(warped,x)[0],1.0)

if __name__=='__main__': unittest.main()
