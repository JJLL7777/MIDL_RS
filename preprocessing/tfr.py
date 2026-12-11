"""Minimal TFRecord + tf.train.Example reader (no TensorFlow / protobuf needed)."""
import struct

def records(path):
    with open(path, "rb") as f:
        while True:
            h = f.read(12)
            if len(h) < 12: return
            n = struct.unpack("<Q", h[:8])[0]
            d = f.read(n); f.read(4)
            yield d

def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7F) << s; s += 7
        if c < 0x80: return r, i

def _fields(b):
    i = 0
    while i < len(b):
        k, i = _varint(b, i); fn, wt = k >> 3, k & 7
        if wt == 0: v, i = _varint(b, i)
        elif wt == 2: l, i = _varint(b, i); v = b[i:i+l]; i += l
        elif wt == 5: v = b[i:i+4]; i += 4
        elif wt == 1: v = b[i:i+8]; i += 8
        else: raise ValueError(wt)
        yield fn, wt, v

def example(b):
    out = {}
    for fn, _, feats in _fields(b):                 # Example.features
        for _, _, entry in _fields(feats):          # map entries
            key = val = None
            for f2, _, v in _fields(entry):
                if f2 == 1: key = v.decode()
                else: val = v
            for kind, _, lst in _fields(val):       # Feature oneof
                if kind == 1:   out[key] = [v for _, _, v in _fields(lst)]
                elif kind == 3:
                    vals = []
                    for _, wt, v in _fields(lst):
                        if wt == 2:
                            j = 0
                            while j < len(v): x, j = _varint(v, j); vals.append(x)
                        else: vals.append(v)
                    out[key] = vals
                elif kind == 2: out[key] = lst      # float_list unused here
    return out
