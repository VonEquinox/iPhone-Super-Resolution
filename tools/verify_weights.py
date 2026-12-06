#!/usr/bin/env python3
"""Verify every bundled FP16 tensor is the exact quantization of the FP32 EMA."""
import json
import struct

import numpy as np
import torch

from n7v5 import BIN,EMA,WEIGHTS,sha


def main():
    provenance = json.loads((WEIGHTS/'provenance.json').read_text())
    if sha(BIN) != provenance['app_file_sha256'] or sha(EMA) != provenance['ema_only_sha256']:
        raise ValueError('A bundled weight file failed SHA-256 verification')
    data = BIN.read_bytes()
    magic,version,length,reserved = struct.unpack_from('<4sIII',data)
    if (magic,version,reserved) != (b'N7V5',1,0):
        raise ValueError('Invalid N7V5 file header')
    header = json.loads(data[16:16+length])
    checkpoint = torch.load(EMA,map_location='cpu',weights_only=True)
    tensors = checkpoint['ema']
    if checkpoint['step'] != header['source_step'] or checkpoint['contract'] != header['contract']:
        raise ValueError('Incompatible model contract or step')
    if set(tensors) != {row['name'] for row in header['tensors']} or len(tensors) != 184:
        raise ValueError('Tensor name or count mismatch')
    for row in header['tensors']:
        name = row['name']
        exported = np.frombuffer(data,dtype='<u2',count=row['nbytes']//2,offset=row['offset']).reshape(row['shape'])
        source = tensors[name].to(torch.float16).numpy().view(np.uint16)
        if not np.array_equal(exported,source):
            raise ValueError(f'FP16 mismatch: {name}')
    print(f'Verified {len(tensors)} tensors against the FP32 EMA checkpoint bit-for-bit after FP16 conversion.')


if __name__=='__main__':
    main()
