#!/usr/bin/env python3
"""Inspect the weights or run N7-M v5 on a seven-frame evidence bundle."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'weights'
BIN = WEIGHTS / 'n7v5-m-ema-fp16.bin'
EMA = WEIGHTS / 'n7v5-m-step-00008624-ema.pt'
SAMPLE = ROOT / 'sample'
FILES = {'raw': 'raw.f32', 'kinds': 'kinds.u8', 'flow': 'flow.f32', 'reliability': 'reliability.f32'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inspect(args):
    manifest = json.loads((WEIGHTS/'manifest.json').read_text())
    data = BIN.read_bytes()
    magic, version, length, reserved = struct.unpack_from('<4sIII',data)
    if (magic,version,reserved) != (b'N7V5',1,0) or hashlib.sha256(data).hexdigest() != manifest['weights_sha256']:
        raise ValueError('Weight file does not match the bundled manifest')
    header = json.loads(data[16:16+length])
    rows = header['tensors']
    if args.tensor:
        row = next((row for row in rows if row['name'] == args.tensor), None)
        if row is None:
            raise ValueError(f'Unknown tensor {args.tensor}')
        if args.save_npy:
            import numpy as np
            tensor = np.frombuffer(data,dtype='<f2',count=row['nbytes']//2,offset=row['offset']).reshape(row['shape'])
            with args.save_npy.open('xb') as stream:
                np.save(stream,tensor,allow_pickle=False)
            print(args.save_npy)
        else:
            print(json.dumps(row,indent=2))
    else:
        if args.save_npy:
            raise ValueError('--save-npy requires --tensor')
        print(f"{manifest['model']} / EMA step {manifest['source_step']} / {len(rows)} tensors / {manifest['parameter_count']:,} parameters")
        for row in rows:
            print(row['name'],row['dtype'],'×'.join(map(str,row['shape'])))


def seal(metadata_path):
    meta = json.loads(metadata_path.read_text())
    for row in meta['arrays'].values():
        path = metadata_path.parent/row['path']
        if path.stat().st_size != row['bytes']:
            raise ValueError(f'Invalid file size: {path}')
        row['sha256'] = sha(path)
    metadata_path.write_text(json.dumps(meta,indent=2)+'\n')


def export_evidence(args):
    out = args.output.resolve()
    if out.exists():
        raise ValueError('Choose a new evidence directory')
    out.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([ROOT/'bin/f5-front-end','export',args.input.resolve(),
                    ROOT/'native/research/F5Kernels.metal',out,'--no-base'],check=True)
    seal(out/'metadata.json')
    print(out/'metadata.json')


def torch_run(args,evidence,meta):
    sys.path.insert(0,str(ROOT/'research'))
    import torch
    from n7.infer import run_inference
    torch.set_num_threads(min(4,torch.get_num_threads()))
    with tempfile.TemporaryDirectory(prefix='n7v5-evidence-') as name:
        temp = Path(name)
        bundle = temp/'bundle'
        bundle.mkdir()
        for key in FILES:
            path = evidence/meta['arrays'][key]['path']
            target = bundle/path.name
            if path.stat().st_dev == bundle.stat().st_dev:
                target.hardlink_to(path)
            else:
                shutil.copyfile(path,target)
        matrix = meta['render']['camera_to_linear_srgb']
        numeric = dict(cfa=meta['cfa'],output_dimensions=[2*meta['width'],2*meta['height']],
                       camera_to_linear_srgb_float32=matrix,path_independent_sha256=sha(evidence/'metadata.json'))
        render_digest = hashlib.sha256(json.dumps(meta['render'],sort_keys=True).encode()).hexdigest()
        frames = list(range(1,8))
        entry = dict(numerical_spec=numeric,render_contract_sha256=render_digest,frames_1based=frames,reference_frame_1based=1)
        meta['comparison'] = dict(scene='burst',frames_1based=frames,reference_frame_1based=1,
                                  spec_numerical_sha256=numeric['path_independent_sha256'],render_contract_sha256=render_digest)
        (bundle/'metadata.json').write_text(json.dumps(meta))
        protocol = temp/'protocol.json'
        protocol.write_text(json.dumps(dict(scenes={'burst':entry})))
        return run_inference(bundle,EMA,protocol,'burst',args.output,device=args.backend,
                             tile=args.tile or 256,overlap=args.overlap if args.overlap is not None else 128,
                             precision='fp32',exact=False,weights='ema')


def fuse(args):
    out = args.output
    evidence = args.evidence.resolve()
    meta = json.loads((evidence/'metadata.json').read_text())
    if meta.get('schema') != 'glasscam-route-b-evidence-v1' or meta['frames'] != 7:
        raise ValueError('Expected a seven-frame N7 evidence bundle')
    for key in FILES:
        row = meta['arrays'][key]
        if Path(row['path']).name != row['path']:
            raise ValueError('Evidence paths must be local filenames')
        if sha(evidence/row['path']) != row['sha256']:
            raise ValueError(f'Evidence SHA-256 mismatch: {key}')
    if args.backend == 'metal':
        out.mkdir(parents=True,exist_ok=False)
        subprocess.run([ROOT/'bin/n7v5-metal',evidence,BIN,ROOT/'native/product/N7V5Kernels.metal',out/'camera.f32',
                        str(args.tile or 128),str(args.overlap if args.overlap is not None else 32)],check=True)
        run = {'camera':{'shape':[2*meta['height'],2*meta['width'],4],'dtype':'<f4'},'device':'metal','model_arithmetic':'fp16'}
    else:
        run = torch_run(args,evidence,meta)
    run['render'] = meta['render']
    (out/'run.json').write_text(json.dumps(run,indent=2)+'\n')
    if args.jpeg:
        render_jpeg(out,run,args.ev)


def native_render(args):
    if args.output.exists():
        raise ValueError('Choose a new linear output file')
    subprocess.run([ROOT/'bin/f5-front-end','render',args.metadata,ROOT/'native/research/F5Kernels.metal',
                    args.camera,args.output],check=True)


def render_jpeg(out,run,ev):
    import numpy as np
    from PIL import Image,ImageCms
    shape = tuple(run['camera']['shape'])
    camera = np.memmap(out/'camera.f32',mode='r',dtype='<f4',shape=shape)
    matrix = np.asarray(run['render']['camera_to_linear_srgb'],dtype='float32').reshape(3,3)
    rgb = np.empty((*shape[:2],3),dtype='uint8')
    for y in range(0,shape[0],64):
        linear = np.clip((camera[y:y+64,:,:3]@matrix.T)*(2**ev),0,1)
        srgb = np.where(linear<=.0031308,12.92*linear,1.055*np.power(linear,1/2.4)-.055)
        rgb[y:y+64] = np.rint(srgb*255).astype('uint8')
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    Image.fromarray(rgb).save(out/'preview.jpg',quality=94,subsampling=0,icc_profile=profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='command',required=True)
    weights = cmd.add_parser('weights')
    weights.add_argument('--tensor')
    weights.add_argument('--save-npy',type=Path)
    weights.set_defaults(run=inspect)
    export = cmd.add_parser('evidence')
    export.add_argument('input',type=Path,help='F5 integer .spec or normalized Bayer .json')
    export.add_argument('output',type=Path)
    export.set_defaults(run=export_evidence)
    fusion = cmd.add_parser('fuse')
    fusion.add_argument('evidence',type=Path)
    fusion.add_argument('output',type=Path)
    fusion.add_argument('--backend',choices=['metal','mps','cpu','cuda'],default='metal')
    fusion.add_argument('--tile',type=int)
    fusion.add_argument('--overlap',type=int)
    fusion.add_argument('--jpeg',action='store_true')
    fusion.add_argument('--ev',type=float,default=0)
    fusion.set_defaults(run=fuse)
    render = cmd.add_parser('render',help='Apply F5 Stage 3/camera matrix to Metal RGBA output')
    render.add_argument('metadata',type=Path)
    render.add_argument('camera',type=Path)
    render.add_argument('output',type=Path)
    render.set_defaults(run=native_render)
    args = parser.parse_args()
    args.run(args)


if __name__=='__main__':
    main()
