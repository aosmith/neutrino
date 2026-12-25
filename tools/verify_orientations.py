"""Verify GGUF tensor orientation conventions against the Inkling originals.

Dequantizes each F32/Q8_0 tensor in the Inkling-2-Mini GGUF and compares it with the
Inkling safetensors original under candidate byte orders; the winning transform is
what the Neutrino-2 port must replicate.
"""
import json, struct
import numpy as np
from gguf import GGUFReader

GGUF_PATH = '/home/alex/Development/frank/models/inkling-2-mini-uncensored/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf'
SAF = '/tmp/inkling-base/model-00001-of-00001.safetensors'

with open(SAF, 'rb') as f:
    hl = struct.unpack('<Q', f.read(8))[0]
META = json.loads(open(SAF, 'rb').read(8 + hl)[8:].decode())

def read_saf(name):
    info = META[name]
    b, e = info['data_offsets']
    with open(SAF, 'rb') as f:
        f.seek(8 + hl + b)
        raw = f.read(e - b)
    a = np.frombuffer(raw, dtype=np.dtype('V2'))
    u = a.view(np.uint16).astype(np.uint32) << 16
    return np.frombuffer(u.tobytes(), dtype=np.float32), tuple(info['shape'])

def deq(t):
    ty = int(t.tensor_type)
    if ty == 0:
        return np.ascontiguousarray(t.data.copy()).view(np.float32).ravel()
    if ty == 8:  # Q8_0: 34-byte blocks (f16 d + 32 int8)
        raw = np.ascontiguousarray(t.data.copy().view(np.uint8)).reshape(-1, 34)
        d = np.frombuffer(np.ascontiguousarray(raw[:, :2]).tobytes(), dtype=np.float16).astype(np.float32)
        qs = np.ascontiguousarray(raw[:, 2:]).copy().view(np.int8)
        return (qs.astype(np.float32) * d[:, None]).ravel()
    return None

r = GGUFReader(GGUF_PATH)
T = {t.name: t for t in r.tensors}

def check(gguf_name, saf_name, extra=()):
    t = T.get(gguf_name)
    if t is None:
        return None
    A = deq(t)
    if A.size > 4_000_000:
        A = A[:4_000_000]
    O, shape = read_saf(saf_name)
    if O.size > 4_000_000:
        O = O[:4_000_000]
    out = {'ne': [int(x) for x in t.shape], 'type': int(t.tensor_type), 'saf_shape': list(shape)}
    cands = {'as-is': A}
    if A.size == O.size:
        cands['as-is'] = A  # flat equality
    if A.size == O.size and O.ndim == 2 and shape[0] * shape[1] == O.size:
        oT = np.ascontiguousarray(O.reshape(shape).T).ravel()
        cands['T'] = oT
        ne = [int(x) for x in t.shape]
        npshape = tuple(ne[::-1])
        if npshape != shape:
            cands['reshape(np)'] = O.reshape(npshape).ravel()
    best = None
    for k, v in cands.items():
        if v.size != A.size:
            continue
        c = float(np.corrcoef(A.astype(np.float64), v.astype(np.float64))[0, 1])
        if best is None or c > best[1]:
            best = (k, c)
    out['best'] = best[0] if best else None
    out['corr'] = round(best[1], 6) if best else None
    return out

L = lambda i: f'model.llm.layers.{i}.'
res = {}
checks = [
    ('blk.0.attn_q.weight', L(0) + 'attn.wq_du.weight'),
    ('blk.0.attn_k.weight', L(0) + 'attn.wk_dv.weight'),
    ('blk.0.attn_v.weight', L(0) + 'attn.wv_dv.weight'),
    ('blk.0.attn_output.weight', L(0) + 'attn.wo_ud.weight'),
    ('blk.0.attn_gate.weight', L(0) + 'attn.gate_attn.weight'),
    ('blk.0.attn_rel.weight', L(0) + 'attn.wr_du.weight'),
    ('blk.0.attn_rel_bias.weight', L(0) + 'attn.rel_logits_proj.proj'),
    ('blk.0.attn_rel_clip.weight', L(0) + 'attn.rel_l2_clip.scale'),
    ('blk.0.attn_q_clip.weight', L(0) + 'attn.q_l2_clip.scale'),
    ('blk.0.attn_sink_proj.weight', L(0) + 'attn.attn_sink_proj.weight'),
    ('blk.0.attn_norm.weight', L(0) + 'attn_norm.weight'),
    ('blk.0.ffn_norm.weight', L(0) + 'mlp_norm.weight'),
    ('blk.0.attn_post_conv.weight', L(0) + 'attn_sconv.weight'),
    ('blk.0.ffn_post_conv.weight', L(0) + 'mlp_sconv.weight'),
    ('blk.0.attn_k_conv.weight', L(0) + 'attn.k_sconv.weight'),
    ('blk.5.attn_k_conv.weight', L(5) + 'attn.k_sconv.static_w'),
    ('blk.5.attn_k_conv_proj.weight', L(5) + 'attn.k_sconv.weight_proj'),
    ('blk.5.attn_q_inp_norm.weight', L(5) + 'q_input_norm.weight'),
    ('blk.5.attn_k_inp_norm.weight', L(5) + 'k_input_norm.weight'),
    ('blk.5.attn_v_inp_norm.weight', L(5) + 'v_input_norm.weight'),
    ('blk.0.ffn_gate_inp.weight', L(0) + 'mlp.gate.weight'),
    ('blk.0.exp_probs_b.bias', L(0) + 'mlp.gate.bias'),
    ('blk.1.attn_res_query.weight', 'model.llm.attn_res.attn_queries.1'),
    ('blk.5.attn_res_query.weight', 'model.llm.attn_res.attn_queries.5'),
    ('blk.0.ffn_res_query.weight', 'model.llm.attn_res.mlp_queries.0'),
    ('blk.6.loop_msg_query.weight', 'model.llm.middle_cycle_cross_pass_kv_queries'),
    ('blk.6.loop_q_ctrl_down.weight', L(6) + 'controllers.attn.down_weight'),
    ('blk.6.loop_q_ctrl_forget.weight', L(6) + 'controllers.attn.forget_weight'),
    ('blk.6.loop_q_ctrl_gain.weight', L(6) + 'controllers.attn.gain_weight'),
    ('blk.6.loop_k_ctrl_down.weight', L(6) + 'controllers.k.down_weight'),
    ('blk.6.loop_v_ctrl_gain.weight', L(6) + 'controllers.v.gain_weight'),
    ('blk.6.loop_ffn_ctrl_down.weight', L(6) + 'controllers.mlp.down_weight'),
    ('token_embd.weight', 'model.llm.embed.weight'),
    ('token_embd_norm.weight', 'model.llm.embed_norm.weight'),
    ('output.weight', 'model.llm.unembed.weight'),
    ('output_norm.weight', 'model.llm.norm.weight'),
    ('output_res_query.weight', 'model.llm.attn_res.output_query'),
]
for g, s in checks:
    try:
        o = check(g, s)
    except Exception as e:
        o = {'error': str(e)[:80]}
    res[g] = o
    if o and 'best' in o:
        print('%-34s %-46s -> %-12s corr %.4f' % (g, s.split('layers.')[-1] if 'layers.' in s else s, o['best'], o['corr']))
    else:
        print('%-34s %-46s -> %s' % (g, s, o))
json.dump(res, open('/tmp/orientation_report.json', 'w'), indent=1, default=str)
