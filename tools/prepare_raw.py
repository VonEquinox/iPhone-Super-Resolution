#!/usr/bin/env python3
"""Decode seven equal-exposure Bayer RAW files, reference frame first."""
import argparse
import json
from pathlib import Path

import numpy as np
import rawpy
from scipy.optimize import nnls


def block_means(data, size):
    h, w = (dimension//size*size for dimension in data.shape[:2])
    return data[:h,:w].reshape(h//size,size,w//size,size,*data.shape[2:]).mean(axis=(1,3),dtype=np.float32)


def camera_matrix(raw, camera_rgb, crop):
    top, left, height, width = crop
    developed = raw.postprocess(use_camera_wb=True,no_auto_bright=True,output_color=rawpy.ColorSpace.sRGB,
                                gamma=(1,1),output_bps=16,user_flip=0)
    if developed.shape[:2] != (height,width):
        developed = developed[top:top+height,left:left+width]
    if developed.shape[:2] != (height,width):
        raise ValueError('Decoded Bayer and linear preview geometry differ')
    a = block_means(camera_rgb,12).reshape(-1,3)
    b = block_means(developed,24).reshape(-1,3)/65535.
    valid = np.all((b>.002)&(b<.98),axis=1)
    matrix, _, rank, _ = np.linalg.lstsq(a[valid],b[valid],rcond=None)
    if rank != 3:
        raise ValueError('Could not fit the camera-to-sRGB matrix on this reference')
    rmse = float(np.sqrt(np.mean((a[valid]@matrix-b[valid])**2)))
    return matrix.T.astype('float32'),rmse


def noise_model(samples, floor):
    rows = np.concatenate(samples)
    edges = np.quantile(rows[:,0],np.linspace(.02,.98,19))
    groups = [rows[(rows[:,0]>=lo)&(rows[:,0]<hi)] for lo,hi in zip(edges[:-1],edges[1:])]
    points = np.array([(np.median(g[:,0]),np.percentile(g[:,1],12)) for g in groups if len(g)>=30])
    if len(points) < 2:
        raise ValueError('Insufficient signal variation to estimate Bayer noise')
    a,b = nnls(np.column_stack([points[:,0],np.ones(len(points))]),points[:,1])[0]
    return float(a),max(float(b),float(floor))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('raw',type=Path,nargs=7,metavar='RAW')
    args = parser.parse_args()
    paths = [path.resolve(strict=True) for path in args.raw]
    if len(set(paths)) != 7:
        raise ValueError('Supply seven distinct RAW files')
    args.output.mkdir(parents=True,exist_ok=False)
    samples = [[] for _ in range(4)]
    floors = np.zeros(4)
    for idx,path in enumerate(paths):
        with rawpy.imread(str(path)) as decoded:
            if decoded.raw_pattern is None or decoded.raw_pattern.shape != (2,2):
                raise ValueError(f'Expected a 2×2 Bayer CFA: {path.name}')
            size = decoded.sizes
            top,left = size.crop_top_margin or 0,size.crop_left_margin or 0
            height,width = size.crop_height or size.height,size.crop_width or size.width
            if min(height,width)<128 or height%2 or width%2:
                raise ValueError('Expected even Bayer dimensions of at least 128 pixels')
            crop = (top,left,height,width)
            mosaic = decoded.raw_image_visible[top:top+height,left:left+width]
            phase = decoded.raw_colors_visible[top:top+2,left:left+2].ravel()
            cfa = ['RGB'.index(chr(decoded.color_desc[i])) for i in phase]
            if sorted(cfa)!=[0,1,1,2] or mosaic.shape!=(height,width):
                raise ValueError(f'Unsupported Bayer pattern or crop: {path.name}')
            exposure = (decoded.other.iso_speed,decoded.other.shutter_speed,decoded.other.aperture)
            if idx==0:
                identity = (crop,cfa,exposure)
                shape = (7,height,width)
                raw = np.memmap(args.output/'raw.f32',dtype='<f4',mode='w+',shape=shape)
                kinds = np.memmap(args.output/'kinds.u8',dtype='u1',mode='w+',shape=shape)
            elif (crop,cfa,exposure)!=identity:
                raise ValueError(f'Exposure or Bayer coordinates differ: {path.name}')
            black = decoded.black_level_per_channel
            white = decoded.camera_white_level_per_channel or [decoded.white_level]*4
            rgb = np.zeros((height//2,width//2,3),dtype='float32') if idx==0 else None
            for position,channel in enumerate(phase):
                y,x = divmod(position,2)
                span = white[channel]-black[channel]
                if span<=0:
                    raise ValueError(f'Invalid RAW black or white level: {path.name}')
                code = mosaic[y::2,x::2]
                radiance = raw[idx,y::2,x::2]
                radiance[:] = (code.astype('float32')-black[channel])/span
                kinds[idx,y::2,x::2] = np.where(code>=white[channel],1,np.where(code<=black[channel],2,0))
                if rgb is not None:
                    rgb[:,:,cfa[position]] += radiance*(.5 if cfa[position]==1 else 1)
                t = radiance[:radiance.shape[0]//2*2,:radiance.shape[1]//2*2]
                diag = (t[::2,::2]+t[1::2,1::2]-t[::2,1::2]-t[1::2,::2])*.5
                mean = (t[::2,::2]+t[1::2,1::2]+t[::2,1::2]+t[1::2,::2])*.25
                samples[position].append(np.column_stack([block_means(mean,16).ravel(),block_means(diag**2,16).ravel()]))
                floors[position] = max(floors[position],(1/span)**2/12)
            if rgb is not None:
                matrix,rmse = camera_matrix(decoded,rgb,crop)
            print(f'Bayer decoded: {path.name}',flush=True)
    raw.flush()
    kinds.flush()
    alpha,beta = zip(*(noise_model(rows,floor) for rows,floor in zip(samples,floors)))
    payloads = {key:{'path':name,'bytes':(args.output/name).stat().st_size}
                for key,name in [('raw','raw.f32'),('kinds','kinds.u8')]}
    meta = dict(width=width,height=height,frames=7,cfa=cfa,alpha=alpha,beta=beta,exposure_ratios=[1]*7,
                render={'camera_to_linear_srgb':matrix.ravel().tolist()},payloads=payloads,
                frame_order=[p.name for p in paths],color_fit_rmse=rmse)
    spec = args.output/'burst.json'
    spec.write_text(json.dumps(meta,indent=2)+'\n')
    print(spec)


if __name__=='__main__':
    main()
