"""Unpack the MoE experts straight from the MAC container via the codec's trellis unpacker.

The MAC container's moe.meta gives per-expert (gu_rate, dn_rate, gu_offset, dn_offset)
with clean rate codes 4-8, and gu_pay/dn_pay are the concatenated plane payloads - so
packed_all/byte_off/rates/alpha can be built without decoding the wire's rates array.
"""
import json, struct
import numpy as np
import torch
import fermion._neutrino2._gpu._codec as C
import fermion._neutrino2._gpu._unpack as U

MAC = '/work/weights/Neutrino-2/neutrino-2-mac.weights'


def mac_entries():
    f = open(MAC, 'rb')
    f.read(8)
    ln = struct.unpack('<Q', f.read(8))[0]
    hdr = json.loads(f.read(ln))
    f.close()
    m = {e['name']: (e['offset'], e['nbytes']) for e in hdr['entries']}
    return m


def read(m, name):
    f = open(MAC, 'rb')
    off, nb = m[name]
    f.seek(off)
    raw = f.read(nb)
    f.close()
    return raw


m = mac_entries()
raw = read(m, 'L00.moe.meta')
vals = struct.unpack('<512I', raw)
gu_rate = list(vals[0::4]); dn_rate = list(vals[1::4])
gu_off = list(vals[2::4]); dn_off = list(vals[3::4])
gu_pay = np.frombuffer(read(m, 'L00.moe.gu_pay'), dtype=np.uint8).copy()
dn_pay = np.frombuffer(read(m, 'L00.moe.dn_pay'), dtype=np.uint8).copy()
gu_al = np.frombuffer(read(m, 'L00.moe.gu_al'), dtype=np.float16).copy().astype(np.float32).reshape(128, 2304)
dn_al = np.frombuffer(read(m, 'L00.moe.dn_al'), dtype=np.float16).copy().astype(np.float32).reshape(128, 2304)
lut = np.frombuffer(read(m, 'exp_lut_i8'), dtype=np.int8).copy().reshape(1024, 4)
cb = U and None
cb_tbl = C.expand_hyb_l16_table(torch.from_numpy(lut))
print('cb_tbl', tuple(cb_tbl.shape))

packed_all = torch.from_numpy(gu_pay)
exp_byte_off = torch.tensor(gu_off, dtype=torch.int64)
exp_rates = torch.tensor(gu_rate, dtype=torch.int64)
alpha = torch.from_numpy(gu_al)
active_ids = torch.arange(128, dtype=torch.int64)
n_tiles_row = 4
out = U.unpack_hyb_l16_tb_to_bf16(packed_all, exp_byte_off, exp_rates, alpha, cb_tbl, active_ids, n_tiles_row)
print('gu dense', tuple(out.shape), out.dtype, float(out.abs().mean()))
np.save('/work/moe_gu_0.npy', np.ascontiguousarray(out.float().numpy()))

out2 = U.unpack_hyb_l16_tb_to_bf16(torch.from_numpy(dn_pay), torch.tensor(dn_off, dtype=torch.int64),
                                   torch.tensor(dn_rate, dtype=torch.int64), torch.from_numpy(dn_al),
                                   cb_tbl, active_ids, n_tiles_row)
print('dn dense', tuple(out2.shape), out2.dtype, float(out2.abs().mean()))
np.save('/work/moe_dn_0.npy', np.ascontiguousarray(out2.float().numpy()))
json.dump({'done': True}, open('/work/moe_probe2_done.json', 'w'))
