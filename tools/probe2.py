"""Load the Neutrino-2 wire container through fermion's own codec, cache the
dequantized tensors to /work/dequant_cache/, and write three probe tensors.

Run inside the fv51 container:
  docker exec -e OMP_NUM_THREADS=4 fv51 python /work/tools/probe2.py
"""
import json, os, time
import numpy as np
import torch
import fermion._neutrino2._gpu._codec as C

CACHE = '/work/dequant_cache'
os.makedirs(CACHE, exist_ok=True)
t0 = time.time()

if not os.path.exists(f'{CACHE}/attn_0_q_proj.npy'):
    arr = C.load_packed_weights('/work/weights/Neutrino-2/neutrino-2-server.weights', device='cpu')
    print('loaded in %.1f s' % (time.time() - t0), flush=True)
    for li in range(24):
        for name, t in arr['attn'][li].items():
            a = t.float().numpy()
            np.save(f'{CACHE}/attn_{li}_{name}.npy', np.ascontiguousarray(a))
    np.save(f'{CACHE}/embed_w.npy', np.ascontiguousarray(arr['embed_w'].float().numpy()))
    np.save(f'{CACHE}/head_w.npy', np.ascontiguousarray(arr['head_w'].float().numpy()))
    np.save(f'{CACHE}/head_tier1.npy', arr['head_tier1'])
    np.save(f'{CACHE}/exp_cb.npy', np.ascontiguousarray(arr['exp_cb'].float().numpy()))
    np.save(f'{CACHE}/exp_lut_i8.npy', np.ascontiguousarray(arr['exp_lut_i8'].numpy()))
    np.save(f'{CACHE}/router_bias.npy', np.ascontiguousarray(arr['router_bias'].numpy()))
    side = {}
    for k, v in arr['side'].items():
        side[k] = v.float().numpy()
        np.save(f"{CACHE}/side_{k.replace('/', '@')}.npy", np.ascontiguousarray(side[k]))
    json.dump(sorted(arr['side'].keys()), open(f'{CACHE}/side_keys.json', 'w'))
    # keep the compact experts for a later materialization pass
    torch.save(arr['experts_compact'], f'{CACHE}/experts_compact.pt')
    print('cache written in %.1f s' % (time.time() - t0), flush=True)
else:
    print('cache exists', flush=True)

# probes for the host-side validation
q0 = np.load(f'{CACHE}/attn_0_q_proj.npy')
q6 = np.load(f'{CACHE}/attn_6_q_proj.npy')
k0 = np.load(f'{CACHE}/attn_0_k_proj.npy')
print('probe shapes:', q0.shape, q6.shape, k0.shape)
print('q0 absmean %.9g' % np.abs(q0).mean())
json.dump({'done': True, 'seconds': time.time() - t0}, open('/work/probe2_done.json', 'w'))
