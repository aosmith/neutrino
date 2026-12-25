"""Minimal GGUF v3 writer (metadata + tensor infos + 32-byte aligned data).

Streams tensor data through a spill file so the whole payload never sits in RAM.
"""
import os
import struct
import numpy as np

GGUF_MAGIC = b'GGUF'
TYPE_SCALAR = {
    'u8': 0, 'i8': 1, 'u16': 2, 'i16': 3, 'u32': 4, 'i32': 5, 'f32': 6, 'f64': 12,
    'str': 8, 'arr': 9, 'bool': 7,
}
TT_F32 = 0
TT_F16 = 1
TT_Q5_0 = 6
TT_Q8_0 = 8


def _pack_str(s):
    b = s.encode('utf-8')
    return struct.pack('<Q', len(b)) + b


def _pack_val(v, ty):
    if ty == 'u8': return struct.pack('<B', v)
    if ty == 'i8': return struct.pack('<b', v)
    if ty == 'u32': return struct.pack('<I', v)
    if ty == 'i32': return struct.pack('<i', v)
    if ty == 'f32': return struct.pack('<f', v)
    if ty == 'f64': return struct.pack('<d', v)
    if ty == 'bool': return struct.pack('<B', 1 if v else 0)
    if ty == 'str': return _pack_str(v)
    raise ValueError(ty)


def pack_kv(key, value):
    out = _pack_str(key)
    ty = value[0]
    if ty == 'arr':
        ety, vs = value[1], value[2]
        out += struct.pack('<I', TYPE_SCALAR['arr'])
        out += struct.pack('<I', TYPE_SCALAR[ety])
        out += struct.pack('<Q', len(vs))
        for v in vs:
            out += _pack_val(v, ety)
    else:
        out += struct.pack('<I', TYPE_SCALAR[ty])
        out += _pack_val(value[1], ty)
    return out


def quantize_q8_0(x_f32):
    """llama.cpp reference quantize_row_q8_0: d = amax/127, d stored as f16, qs = round(x/d)."""
    x = np.ascontiguousarray(x_f32, dtype=np.float32).ravel()
    assert x.size % 32 == 0, x.size
    nb = x.size // 32
    blocks = x.reshape(nb, 32)
    amax = np.abs(blocks).max(axis=1)
    d = amax / ((1 << 7) - 1)
    id_ = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    dh = np.asarray(d, dtype=np.float16)
    qs = np.rint(blocks * id_[:, None]).astype(np.int8)
    out = np.empty(nb * 34, dtype=np.uint8)
    ob = out.reshape(nb, 34)
    ob[:, 0:2] = dh.view(np.uint8).reshape(nb, 2)
    ob[:, 2:34] = qs.view(np.uint8).reshape(nb, 32)
    return out


def quantize_q5_0(x_f32):
    """llama.cpp reference quantize_row_q5_0: d = max/-16, 5-bit unsigned codes."""
    x = np.ascontiguousarray(x_f32, dtype=np.float32).ravel()
    assert x.size % 32 == 0, x.size
    nb = x.size // 32
    blocks = x.reshape(nb, 32)
    amax = np.abs(blocks).max(axis=1)
    maxv = blocks[np.arange(nb), np.abs(blocks).argmax(axis=1)]
    d = maxv / -16.0
    dh = np.asarray(d, dtype=np.float16)
    d32 = dh.astype(np.float32)
    id_ = np.where(d32 != 0, 1.0 / np.where(d32 != 0, d32, 1.0), 0.0)
    xs = blocks * id_[:, None]
    xi = np.minimum(31, np.trunc(xs + 16.5).astype(np.int64))
    h0 = ((xi[:, 0:16] & 0x10) >> 4).astype(np.uint32)
    h1 = ((xi[:, 16:32] & 0x10) >> 4).astype(np.uint32)
    qhu = np.zeros(nb, dtype=np.uint32)
    for jj in range(16):
        qhu |= h0[:, jj] << np.uint32(jj)
        qhu |= h1[:, jj] << np.uint32(jj + 16)
    qsl = (xi[:, 0:16] & 0xF) | ((xi[:, 16:32] & 0xF) << 4)
    out = np.empty(nb * 22, dtype=np.uint8)
    ob = out.reshape(nb, 22)
    ob[:, 0:2] = dh.view(np.uint8).reshape(nb, 2)
    ob[:, 2:6] = qhu.view(np.uint8).reshape(nb, 4)
    ob[:, 6:22] = qsl.astype(np.uint8)
    return out


class GGUFWriter:
    def __init__(self, spill_path=None):
        import tempfile
        self.kv = []
        self.tensors = []  # (name, shape, gguf_type, offset, nbytes)
        self.spill = spill_path or (tempfile.mkstemp(suffix='.ggufspill')[1])
        self.spill_f = open(self.spill, 'wb')
        self.pos = 0

    def add_kv(self, key, value):
        self.kv.append(pack_kv(key, value))

    def add_tensor(self, name, data, gguf_type, shape=None):
        if shape is None:
            shape = list(data.shape)
        if isinstance(data, np.ndarray) and data.dtype == np.float32 and gguf_type == TT_F32:
            raw = data.astype(np.float32).tobytes()
        else:
            raw = data.tobytes() if isinstance(data, np.ndarray) else bytes(data)
        aligned = (self.pos + 31) & ~31
        pad = aligned - self.pos
        if pad:
            self.spill_f.write(b'\x00' * pad)
        off = aligned
        self.spill_f.write(raw)
        self.tensors.append((name, shape, gguf_type, off, len(raw)))
        self.pos = aligned + len(raw)

    def add_tensor_blocks(self, name, blocks, gguf_type, shape):
        """blocks: uint8/bytes of the quantized payload (or raw bytes)."""
        raw = blocks.tobytes() if isinstance(blocks, np.ndarray) else bytes(blocks)
        aligned = (self.pos + 31) & ~31
        pad = aligned - self.pos
        if pad:
            self.spill_f.write(b'\x00' * pad)
        self.tensors.append((name, shape, gguf_type, aligned, len(raw)))
        self.spill_f.write(raw)
        self.pos = aligned + len(raw)

    def write(self, path):
        self.spill_f.close()
        header = GGUF_MAGIC + struct.pack('<I', 3)
        header += struct.pack('<Q', len(self.tensors))
        header += struct.pack('<Q', len(self.kv))
        kvs = b''.join(self.kv)
        infos = b''
        for name, shape, ty, off, nb in self.tensors:
            infos += _pack_str(name)
            infos += struct.pack('<I', len(shape))
            for d in shape:
                infos += struct.pack('<Q', d)
            infos += struct.pack('<I', ty)
            infos += struct.pack('<Q', off)
        with open(path, 'wb') as f:
            f.write(header)
            f.write(kvs)
            f.write(infos)
            pos = len(header) + len(kvs) + len(infos)
            aligned = (pos + 31) & ~31
            f.write(b'\x00' * (aligned - pos))
            with open(self.spill, 'rb') as s:
                while True:
                    chunk = s.read(32 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
        try:
            os.unlink(self.spill)
        except OSError:
            pass
        return self.pos
