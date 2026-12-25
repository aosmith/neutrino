import json, struct
import numpy as np
import torch
import fermion._neutrino2._gpu._codec as C
import fermion._neutrino2._gpu._unpack as U
MAC = '/work/weights/Neutrino-2/neutrino-2-mac.weights'
f = open(MAC, 'rb'); f.read(8); ln = struct.unpack('<Q', f.read(8))[0]
hdr = json.loads(f.read(ln)); f.close()
m = {e['name']: (e['offset'], e['nbytes']) for e in hdr['entries']}
def read(name):
    f = open(MAC, 'rb'); off, nb = m[name]; f.seek(off); r = f.read(nb); f.close(); return r
vals = struct.unpack('<512I', read('L00.moe.meta'))
gu_rate = list(vals[0::4]); gu_off = list(vals[2::4])
gu_pay = np.frombuffer(read('L00.moe.gu_pay'), dtype=np.uint8).copy()
gu_al = np.frombuffer(read('L00.moe.gu_al'), dtype=np.float16).copy().astype(np.float32).reshape(128, 2304)
lut = np.frombuffer(read('exp_lut_i8'), dtype=np.int8).copy().reshape(1024, 4)
cb_tbl = C.expand_hyb_l16_table(torch.from_numpy(lut))
ids = torch.arange(128, dtype=torch.int64)
alpha = torch.from_numpy(gu_al)
for mul, ntr in [(1,1),(1,2),(1,4),(2,2),(2,4),(4,4),(2,1),(4,1)]:
    offs = torch.tensor([o * mul for o in gu_off], dtype=torch.int64)
    packed = torch.from_numpy(gu_pay)
    try:
        out = U.unpack_hyb_l16_tb_to_bf16(packed, offs, torch.tensor(gu_rate, dtype=torch.int64), alpha, cb_tbl, ids, ntr)
        print('mul %d ntr %d -> OK %s absmean %.6g' % (mul, ntr, tuple(out.shape), float(out.abs().mean())))
    except Exception as e:
        print('mul %d ntr %d -> err %s' % (mul, ntr, str(e)[:90]))
