import json, struct, time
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
lut = np.frombuffer(read('exp_lut_i8'), dtype=np.int8).copy().reshape(1024, 4)
cb_tbl = C.expand_hyb_l16_table(torch.from_numpy(lut))
ids = torch.arange(128, dtype=torch.int64)
t0 = time.time()
meta = {}
for li in range(24):
    vals = struct.unpack('<512I', read(f'L{li:02d}.moe.meta'))
    gu_rate = list(vals[0::4]); dn_rate = list(vals[1::4])
    gu_off = list(vals[2::4]); dn_off = list(vals[3::4])
    for side, rate, offs, pay_name, al_name in [('gu', gu_rate, gu_off, f'L{li:02d}.moe.gu_pay', f'L{li:02d}.moe.gu_al'),
                                                 ('dn', dn_rate, dn_off, f'L{li:02d}.moe.dn_pay', f'L{li:02d}.moe.dn_al')]:
        pay = np.frombuffer(read(pay_name), dtype=np.uint8).copy()
        al = np.frombuffer(read(al_name), dtype=np.float16).copy().astype(np.float32)
        al = al.reshape(128, 2304)
        ntr = 4 if side == 'gu' else 2
        out = U.unpack_hyb_l16_tb_to_bf16(torch.from_numpy(pay), torch.tensor(offs, dtype=torch.int64),
                                          torch.tensor(rate, dtype=torch.int64), torch.from_numpy(al),
                                          cb_tbl, ids, ntr)
        a = np.ascontiguousarray(out.float().numpy())
        np.save(f'/work/moe/{side}_{li}.npy', a)
        meta[f'{side}_{li}'] = {'shape': list(a.shape), 'absmean': float(np.abs(a).mean())}
    print('layer', li, 'done %.1f s' % (time.time() - t0), flush=True)
json.dump(meta, open('/work/moe/meta.json', 'w'))
print('ALL DONE %.1f s' % (time.time() - t0))
