"""Minimal reader for Fermion's FV51 containers (FV51MAC1 mac / FERMV510 wire / FEAG3M01 draft / FERMSPC1 fspec)."""
import struct, json, zlib, os

class FV51:
    def __init__(self, path):
        self.path = path
        f = open(path, 'rb')
        self.magic = f.read(8)
        if self.magic[:5] not in (b'FV51M', b'FERMV', b'FEAG3', b'FERMS') and not self.magic.startswith(b'FV51'):
            pass
        if self.magic in (b'FERMV510', b'FERMSPC1'):
            ln = struct.unpack('<I', f.read(4))[0]
            f.read(32)
            self.header = json.loads(zlib.decompress(f.read(ln)))
            self.data_start = 44 + ln
        else:
            ln = struct.unpack('<Q', f.read(8))[0]
            self.header = json.loads(f.read(ln))
            self.data_start = None
        self.entries = self.header.get('entries')
        self.f = f
        self._map = None

    def entry_map(self):
        if self._map is None:
            if self.data_start is None:
                self._map = {e['name']: (e['offset'], e['nbytes'], e['dtype'], e['shape']) for e in self.entries}
            else:
                # wire format: [path..., nbytes, sha256]; offsets are cumulative in listed order
                self._map = {}
                off = self.data_start
                for e in self.entries:
                    name = '.'.join(str(x) for x in e[0])
                    nb = e[1]
                    self._map[name] = (off, nb, e[3] if len(e) > 3 else None, e[4] if len(e) > 4 else None)
                    off += nb
        return self._map

    def read(self, name):
        m = self.entry_map()
        off, nb, dtype, shape = m[name]
        self.f.seek(off)
        return self.f.read(nb)

    def tensor(self, name):
        import numpy as np
        raw = self.read(name)
        m = self.entry_map()
        off, nb, dtype, shape = m[name]
        if self.data_start is None:
            dt = dtype
            sh = shape
        else:
            dt, sh = dtype, shape
        return np.frombuffer(raw, dtype=np.dtype(dt)).reshape(sh)

def bf16_to_f32(u8):
    import numpy as np
    u = u8.view(np.uint16).astype(np.uint32) << 16
    return u.view(np.float32) if hasattr(u, 'view') else np.frombuffer(u.tobytes(), dtype=np.float32)
