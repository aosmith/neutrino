import numpy as np, torch
import fermion._neutrino2._gpu._codec as C
lut = torch.from_numpy(np.load('/work/dequant_cache/exp_lut_i8.npy').astype(np.int8))
mine = C.expand_hyb_l16_table(lut)
ldr = torch.from_numpy(np.load('/work/dequant_cache/exp_cb.npy'))
print('mine', tuple(mine.shape), 'loader', tuple(ldr.shape))
print('equal:', torch.equal(mine.float(), ldr))
print('mine[:4]', mine[:4])
print('ldr[:4]', ldr[:4])
