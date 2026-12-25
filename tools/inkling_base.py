"""Reader for the original Inkling-2-Mini safetensors (bf16)."""
import json, struct
import numpy as np

class Safetensors:
    def __init__(self, path):
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.meta = json.loads(self.f.read(n))
        self.data_start = 8 + n
        self.f.seek(0, 2); self.size = self.f.tell()
    def tensor(self, name):
        info = self.meta[name]
        dt = {'BF16': np.dtype('V2'), 'F32': np.dtype('<f4'), 'F16': np.dtype('<f2'), 'I64': np.dtype('<i8'), 'I32': np.dtype('<i4')}[info['dtype']]
        b, e = info['data_offsets']
        self.f.seek(self.data_start + b)
        raw = self.f.read(e - b)
        a = np.frombuffer(raw, dtype=dt)
        if dt == np.dtype('V2'):
            u = a.view(np.uint16).astype(np.uint32) << 16
            a = np.frombuffer(u.tobytes(), dtype=np.float32)
        return a.reshape(info['shape'])
    def names(self):
        return [k for k in self.meta if k != '__metadata__']
