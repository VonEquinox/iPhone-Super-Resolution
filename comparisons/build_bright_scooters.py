"""Render the night scooters crop at +2 EV from the common linear image grid."""
import argparse
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
from build_comparisons import HEIGHT, WIDTH, board, demosaic, enhanced_roi, evidence_arrays, sharpness, write_camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--n7', type=Path, required=True, help='Night inference directory with camera.f32 and run.json')
    parser.add_argument('--output', type=Path, required=True, help='New folder for the PNG and provenance')
    args = parser.parse_args()
    context = args.context.resolve()
    sys.path.insert(0, str(context/'tools/benchmark'))
    from compare import display_u8, load_protocol, png_array, quality_module, validate_camera_manifest
    from protocol import file_identity, sha256

    protocol_path = context/'tools/benchmark/protocol.json'
    protocol = load_protocol(protocol_path)
    item = protocol['scenes']['night']
    region = dict(next(roi for roi in item['regions'] if roi['id'] == 'scooters'), exposure_ev=2)
    x, y, width, height = region['rect']
    quality = quality_module(context, protocol)
    def display(rgb, ev):
        return display_u8(rgb, ev, quality)

    n7_camera = args.n7/'camera.f32'
    manifest_path = args.n7/'run.json'
    manifest = json.loads(manifest_path.read_text())
    validate_camera_manifest(manifest, 'night', item, n7_camera)
    expected_sha = '0bb336fc8801f21de935233746ad80c90a80e90bb383e6aff49d23b68530ee08'
    if manifest['model']['checkpoint_sha256'] != expected_sha or manifest['render_contract_sha256'] != item['render_contract_sha256']:
        raise ValueError('N7 checkpoint or render contract mismatch')
    evidence = evidence_arrays(args.evidence)
    if evidence['comparison']['render_contract_sha256'] != item['render_contract_sha256']:
        raise ValueError('Night evidence does not match the protocol')
    for payload in evidence['arrays'].values():
        if sha256(args.evidence/payload['path']) != payload['sha256']:
            raise ValueError('Night evidence hash mismatch')
    renderer = protocol['renderer']
    for key in ('executable', 'library'):
        record = renderer[key]
        file_identity(context, record['path'], record)
    spec = context/item['spec']['path']
    file_identity(context, item['spec']['path'], item['spec'])
    env = {k:v for k,v in os.environ.items() if not k.startswith(('F5_', 'PK_'))}
    k7_record = item['baselines']['K7']['plus2ev']
    k7 = Image.fromarray(png_array(context, k7_record, {})[y:y+height, x:x+width])
    scores = sharpness(evidence)
    selected = int(np.argmax(scores))
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='scooters-', dir=args.output.parent) as temp_name:
        temp = Path(temp_name)
        def render(camera, stem):
            rgba = temp/(stem+'.rgba')
            subprocess.run([context/renderer['executable']['path'], 'render',
                            context/renderer['library']['path'], spec, camera, rgba], check=True, env=env)
            if rgba.stat().st_size != WIDTH*HEIGHT*16:
                raise ValueError('Unexpected common display grid')
            return np.memmap(rgba, mode='r', dtype='<f4', shape=(HEIGHT,WIDTH,4))
        n7_linear = render(n7_camera, 'n7')
        lucky_camera = temp/'lucky.f32'
        write_camera(demosaic(evidence['raw'][selected], evidence['cfa']), evidence['flow'][selected], lucky_camera, selected==0)
        lucky_linear = render(lucky_camera, 'lucky')
        n7 = Image.fromarray(display(n7_linear[y:y+height, x:x+width, :3], 2))
        lucky = Image.fromarray(display(lucky_linear[y:y+height, x:x+width, :3], 2))
        enhanced = enhanced_roi(lucky_linear, region, 6, display)
        path = args.output/'scooters-plus2ev.png'
        board((n7,k7,lucky,enhanced), 'NIGHT   |   SCOOTERS   |   +2 EV   |   100%', path)
    receipt = dict(scene='night', region_id='scooters', rect=region['rect'], exposure_ev=2,
                   protocol_sha256=sha256(protocol_path), render_contract_sha256=item['render_contract_sha256'],
                   n7_run=manifest, n7_frames_1based=item['frames_1based'],
                   k7_source=k7_record, lucky_frame_1based=item['frames_1based'][selected],
                   lucky_scores=scores, nlm_h=6, nlm_h_color=6,
                   board_path=path.name, board_sha256=sha256(path))
    (args.output/'scooters-plus2ev.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(dict(sha256=receipt['board_sha256'], lucky_frame=receipt['lucky_frame_1based'])), flush=True)


if __name__ == '__main__':
    main()
