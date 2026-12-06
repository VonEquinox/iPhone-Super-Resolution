"""Four fixed N7 V5 comparisons using the original GlassCam benchmark workspace."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont

WIDTH, HEIGHT = 5656, 4242
METHODS = ['N7 V5', 'K7 Stormer', 'Lucky Image', 'Lucky Image + Denoise + Sharpen']
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()


def sharpness(evidence):
    green = np.flatnonzero(np.asarray(evidence['cfa']) == 1)
    raw = evidence['raw']
    kinds = evidence['kinds']
    scores = []
    for f in range(7):
        sites = [(int(g)//2, int(g)%2) for g in green]
        value = sum(raw[f, y::2, x::2] for y, x in sites) * np.float32(.5)
        valid = np.logical_and.reduce([kinds[f, y::2, x::2] == 0 for y, x in sites])
        smooth = cv2.GaussianBlur(value, (0, 0), 1.1)
        grad = sum(cv2.Sobel(smooth, cv2.CV_32F, dx, dy, ksize=3, scale=.125)**2
                   for dx, dy in [(1, 0), (0, 1)])
        variance = sum(evidence['noise_alpha'][f][g]*np.maximum(value, 0)+evidence['noise_beta'][f][g] for g in green)*.25
        # The exact white-noise gain of Gaussian filtering followed by the two Sobel filters.
        impulse = np.zeros((25, 25), np.float32)
        impulse[12, 12] = 1
        kernel = cv2.GaussianBlur(impulse, (0, 0), 1.1)
        gain = sum(float(np.square(cv2.Sobel(kernel, cv2.CV_32F, dx, dy, ksize=3, scale=.125)).sum())
                   for dx, dy in [(1, 0), (0, 1)])
        energy = grad - gain*variance
        valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        margin = 24
        usable = energy[margin:-margin, margin:-margin][valid[margin:-margin, margin:-margin]]
        if usable.size == 0:
            raise ValueError('No valid green samples for frame selection')
        cap = np.quantile(usable, .995)
        scores.append(float(np.minimum(usable, cap).mean(dtype=np.float64)))
    return scores


def demosaic(raw, cfa):
    """Malvar, He and Cutler 5x5 filters, preserving native signed float samples."""
    green_at_rb = np.array([[0,0,-1,0,0], [0,0,2,0,0], [-1,2,4,2,-1], [0,0,2,0,0], [0,0,-1,0,0]], np.float32)/8
    rb_at_green_horizontal = np.array([[0,0,.5,0,0], [0,-1,0,-1,0], [-1,4,5,4,-1], [0,-1,0,-1,0], [0,0,.5,0,0]], np.float32)/8
    rb_at_rb = np.array([[0,0,-1.5,0,0], [0,2,0,2,0], [-1.5,0,6,0,-1.5], [0,2,0,2,0], [0,0,-1.5,0,0]], np.float32)/8
    filters = [cv2.filter2D(raw, cv2.CV_32F, kernel) for kernel in
               (green_at_rb, rb_at_green_horizontal, rb_at_green_horizontal.T, rb_at_rb)]
    mosaic = np.asarray(cfa).reshape(2, 2)
    rgb = np.empty((*raw.shape, 3), dtype=np.float32)
    for y in range(2):
        for x in range(2):
            known = mosaic[y, x]
            for target in range(3):
                if target == known:
                    result = raw
                elif target == 1:
                    result = filters[0]
                elif known == 1:
                    result = filters[1 if mosaic[y, 1-x] == target else 2]
                else:
                    result = filters[3]
                rgb[y::2, x::2, target] = result[y::2, x::2]
    return rgb


def write_camera(rgb, flow, path, reference):
    """Sample the chosen frame on 2x reference lattice j/2-.25 using frozen flow centers."""
    height, width, _ = rgb.shape
    output = np.memmap(path, mode='w+', dtype='<f4', shape=(2*height, 2*width, 3))
    x = np.arange(2*width, dtype=np.float32)/2-.25
    for top in range(0, 2*height, 128):
        y = np.arange(top, min(top+128, 2*height), dtype=np.float32)/2-.25
        xx, yy = np.meshgrid(x, y)
        if not reference:
            d = cv2.remap(flow, (xx+.5)/16-.5, (yy+.5)/16-.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            xx += d[..., 0]
            yy += d[..., 1]
        output[top:top+len(y)] = cv2.remap(rgb, xx, yy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    output.flush()


def evidence_arrays(folder):
    data = json.loads((folder/'metadata.json').read_text())
    for name in ['raw', 'kinds', 'flow']:
        row = data['arrays'][name]
        data[name] = np.memmap(folder/row['path'], mode='r', dtype=row['dtype'], shape=tuple(row['shape']))
    return data


def process(image, strength):
    # Select NLM strength by capture ISO, then use the same restrained luma USM for every scene.
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    clean = cv2.cvtColor(cv2.fastNlMeansDenoisingColored(bgr, None, strength, strength, 7, 21), cv2.COLOR_BGR2RGB)
    luma = clean @ LUMA
    detail = luma-cv2.GaussianBlur(luma, (0, 0), 1.15)
    detail = np.sign(detail)*np.maximum(np.abs(detail)-1., 0)
    return np.clip(np.rint(clean + .65*np.clip(detail, -18, 18)[..., None]), 0, 255).astype(np.uint8)


def enhanced_roi(linear, region, strength, display):
    x, y, w, h = region['rect']
    pad = 40
    x0, y0 = max(0, x-pad), max(0, y-pad)
    tile = display(linear[y0:y+h+pad, x0:x+w+pad, :3], region['exposure_ev'])
    result = process(tile, strength)
    return Image.fromarray(result[y-y0:y-y0+h, x-x0:x-x0+w])


def board(images, name, dest):
    width, height = images[0].size
    if any(image.size != (width, height) for image in images):
        raise ValueError(f'Panel geometry differs for {name}')
    border, label, header = 8, 36, 44
    canvas = Image.new('RGB', (2*width+3*border, 2*(height+label)+3*border+header), '#111820')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=20)
    draw.text((border+9, 14), name, font=font, fill='#e8eef5')
    draw.line((border, header, canvas.width-border, header), fill='#445569', width=1)
    for i, (image, method) in enumerate(zip(images, METHODS)):
        x = border + (i%2)*(width+border)
        y = header + border + (i//2)*(height+label+border)
        draw.rectangle((x, y, x+width-1, y+label-1), fill='#1f2b39' if i==0 else '#1a232e')
        draw.text((x+9,y+8), method, font=font, fill='#f1f4f8')
        canvas.paste(image, (x, y+label))
        if np.any(np.asarray(canvas.crop((x,y+label,x+width,y+label+height))) != np.asarray(image)):
            raise ValueError('Panel source pixels were modified')
    canvas.save(dest, icc_profile=ICC, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--v5-previews', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    context = args.context.resolve()
    sys.path.insert(0,str(context/'tools/benchmark'))
    from compare import display_u8, load_protocol, png_array, quality_module
    from protocol import file_identity, sha256
    protocol_path = context/'tools/benchmark/protocol.json'
    protocol = load_protocol(protocol_path)
    quality = quality_module(context, protocol)
    display = lambda rgb, ev: display_u8(rgb, ev, quality)
    renderer = protocol['renderer']
    for key in ('executable', 'library'):
        record = renderer[key]
        file_identity(context, record['path'], record)
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(methods=METHODS, opencv=cv2.__version__, numpy=np.__version__, protocol_sha256=sha256(protocol_path), scenes={})
    cv2.setNumThreads(5)
    for scene, item in protocol['scenes'].items():
        out = args.output/scene
        out.mkdir()
        source = args.evidence/scene
        evidence = evidence_arrays(source)
        if evidence['comparison']['render_contract_sha256'] != item['render_contract_sha256']:
            raise ValueError(f'Evidence/protocol mismatch: {scene}')
        candidate = args.v5_previews/scene
        manifest = json.loads((candidate/'candidate.json').read_text())
        if manifest['render_contract_sha256'] != item['render_contract_sha256']:
            raise ValueError(f'N7/protocol mismatch: {scene}')
        sha = manifest['camera_manifest']['model']['checkpoint_sha256']
        if sha != '0bb336fc8801f21de935233746ad80c90a80e90bb383e6aff49d23b68530ee08':
            raise ValueError(f'N7 checkpoint mismatch: {scene}')
        scores = sharpness(evidence)
        selected = int(np.argmax(scores))
        selection = item['frames_1based'][selected]
        strength = 6 if item['iso'] >= 800 else 3
        print(scene, 'selected source frame',selection,'reference',item['reference_frame_1based'],flush=True)
        rec = dict(frames_1based=item['frames_1based'],reference_frame_1based=item['reference_frame_1based'],
                   lucky_frame_1based=selection,lucky_scores=scores,nlm_h=strength,nlm_h_color=strength,
                   iso=item['iso'],exposure_seconds=item['exposure_seconds'],k7_frames_1based=item['baselines']['K7']['frames_1based'],
                   k7_reference_frame_1based=item['baselines']['K7']['reference_frame_1based'],n7_checkpoint_sha256=sha,
                   render_contract_sha256=item['render_contract_sha256'],evidence_arrays=evidence['arrays'],
                   n7_candidate_json_sha256=sha256(candidate/'candidate.json'), panels={})
        record['scenes'][scene] = rec
        with tempfile.TemporaryDirectory(prefix='lucky-',dir=args.output.parent) as tmp:
            temp = Path(tmp)
            camera = temp/'camera.f32'
            rgba = temp/'linear-srgb.rgba'
            rgb = demosaic(evidence['raw'][selected], evidence['cfa'])
            write_camera(rgb, evidence['flow'][selected], camera, selected==0)
            del rgb
            cmd = [context/renderer['executable']['path'],'render',context/renderer['library']['path'],
                   context/item['spec']['path'],camera,rgba]
            subprocess.run(cmd,check=True,env={k:v for k,v in os.environ.items() if not k.startswith(('F5_','PK_'))})
            if rgba.stat().st_size != WIDTH*HEIGHT*16:
                raise ValueError('Unexpected geometry from common renderer')
            linear = np.memmap(rgba,mode='r',dtype='<f4',shape=(HEIGHT,WIDTH,4))
            rendered = np.empty((HEIGHT,WIDTH,3),np.uint8)
            for top in range(0,HEIGHT,128):
                tile = linear[top:top+128,:,:3]
                if not np.isfinite(tile).all(): raise ValueError('Nonfinite common renderer result')
                rendered[top:top+128] = display(tile,0)
            k7 = item['baselines']['K7']
            cache = {}
            k7_full = png_array(context,k7['full'],cache)
            def read_n7(path, expected):
                if sha256(path) != expected:
                    raise ValueError(f'N7 preview hash mismatch: {path}')
                with Image.open(path) as im: return im.convert('RGB')
            overview = manifest['overview']
            n7_overview = read_n7(candidate/overview['path'],overview['sha256'])
            def overview_image(image):
                image.thumbnail((720,720),Image.Resampling.LANCZOS)
                return image
            enhanced_full = process(rendered,strength)
            board([overview_image(im) for im in (n7_overview,Image.fromarray(k7_full),Image.fromarray(rendered),Image.fromarray(enhanced_full))],
                  f'{scene.upper()}   |   FULL FRAME   |   0 EV',out/'overview.png')
            rec['panels']['overview'] = dict(board_sha256=sha256(out/'overview.png'),n7_sha256=overview['sha256'],k7_sha256=k7['full']['sha256'])
            for region in item['regions']:
                name, ev = region['id'], region['exposure_ev']
                x,y,w,h = region['rect']
                n7_src = manifest['regions'][name]
                n7 = read_n7(candidate/n7_src['png'],n7_src['sha256'])
                if name in k7['roi_png']:
                    k7_src = k7['roi_png'][name]
                    k7_image = Image.fromarray(png_array(context,k7_src,cache))
                else:
                    k7_src = k7['plus2ev' if ev == 2 else 'full']
                    k7_image = Image.fromarray(png_array(context,k7_src,cache)[y:y+h,x:x+w])
                lucky = Image.fromarray(display(linear[y:y+h,x:x+w,:3],ev) if ev else rendered[y:y+h,x:x+w])
                enhanced = enhanced_roi(linear,region,strength,display) if ev else Image.fromarray(enhanced_full[y:y+h,x:x+w])
                board((n7,k7_image,lucky,enhanced),f'{scene.upper()}   |   {name.upper()}   |   {ev:+d} EV   |   100%',out/(name+'.png'))
                rec['panels'][name] = dict(rect=region['rect'],exposure_ev=ev,board_sha256=sha256(out/(name+'.png')),
                                           n7_sha256=n7_src['sha256'],k7_sha256=k7_src['sha256'])
            del linear, rendered, k7_full, enhanced_full, cache
        del evidence
        (args.output/'provenance.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__ == '__main__':
    main()
