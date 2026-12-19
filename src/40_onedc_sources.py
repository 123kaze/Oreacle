"""Prepare the two fixed confirmation strata locally, without running a codec.

Read only image bytes from pinned archives. No archive paths or scripts are extracted.
Materialize the chosen decoded RGB pixels as new PNGs to avoid JPEG decoder drift.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import zipfile

from PIL import Image, __version__ as PIL_VERSION

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    'BSDS500': ('https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz',
                '97e49d31764f3912f0c4122707d53062ac9e783ba0f095e447a4d53c1a41af8e', 200),
    'CLICMobile': ('https://data.vision.ee.ethz.ch/cvl/clic/mobile_valid_2020.zip',
                   'ff0280382eeb32fdceb28c81a7f47ac9ad86d933ebe901680845635d04e47a10', 61),
}
HISTORY_SHA = '346d329ad77aa1235ad82ed1028ecabdadb5a721824723191f8cf35be22c25db'
COUNT = 30
SALT = 'OneDC-confirm40-v1'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(im):
    return sha(f'{im.width}x{im.height}:'.encode() + im.convert('RGB').tobytes())


def history(split, protocol):
    parts = json.loads(split.read_bytes())['splits']
    old = json.loads(protocol.read_bytes())['images']
    seen = {r['rgb_sha256'] for rows in [*parts.values(), old] for r in rows}
    if len(seen) != 965 or sha(json.dumps(sorted(seen)).encode()) != HISTORY_SHA:
        raise ValueError('Historical reference identities do not match DIV2K, Kodak and CLIC Pro')
    return seen


def members(ds, path):
    if file_sha(path) != ARCHIVES[ds][1]:
        raise ValueError(f'Unexpected {ds} archive digest')
    if ds == 'BSDS500':
        with tarfile.open(path, 'r:gz') as f:
            for x in f:
                name = PurePosixPath(x.name)
                if (x.isfile() and str(name.parent) == 'BSR/BSDS500/data/images/test'
                        and name.suffix == '.jpg' and x.size < 16 << 20):
                    yield x.name, f.extractfile(x).read()
    else:
        with zipfile.ZipFile(path) as f:
            for x in f.infolist():
                name = PurePosixPath(x.filename)
                if (str(name.parent) == 'valid' and name.suffix == '.png'
                        and not name.name.startswith('.') and x.file_size < 32 << 20):
                    yield x.filename, f.read(x)


def dhash(im):
    # Near-duplicate screen among incoming images; not evidence of disjoint pretraining.
    v = list(im.convert('L').resize((9, 8), Image.Resampling.LANCZOS).tobytes())
    return sum(int(v[9*y+x] > v[9*y+x+1]) << (8*y+x) for y in range(8) for x in range(8))


def prepare(archives, seen, out):
    out.mkdir(parents=True, exist_ok=False)
    selected, excluded, inventory, accepted = [], [], {}, []
    for ds in ARCHIVES:
        entries = list(members(ds, archives[ds]))
        if len(entries) != ARCHIVES[ds][2] or len({name for name, _ in entries}) != len(entries):
            raise ValueError(f'Incomplete or ambiguous archive: {ds}')
        entries.sort(key=lambda pair: sha(f'{SALT}:{ds}:{pair[0]}'.encode()))
        inventory[ds] = len(entries)
        folder = out/ds
        folder.mkdir()
        count = 0
        for member, data in entries:
            with Image.open(io.BytesIO(data)) as original:
                if (original.format != ('JPEG' if ds == 'BSDS500' else 'PNG') or
                        min(original.size) < 64 or max(original.size) > 2048):
                    raise ValueError(f'Unexpected source format or size: {member}')
                im = original.convert('RGB')
            rgb, dh = identity(im), dhash(im)
            if rgb in seen or any(bin(dh ^ other).count('1') <= 4 for other in accepted):
                excluded.append(dict(dataset=ds, member=member,
                                     why='same_rgb' if rgb in seen else 'new_set_dhash_le_4'))
                continue
            name = f'{ds}_{count:02d}.png'
            im.save(folder/name, format='PNG', compress_level=1)
            selected.append(dict(dataset=ds, name=name, member=member, source_sha256=sha(data),
                                 width=im.width, height=im.height, rgb_sha256=rgb,
                                 crop_xywh=[0, 0, im.width, im.height], seed=40000+len(selected)))
            seen.add(rgb)
            accepted.append(dh)
            count += 1
            if count == COUNT:
                break
        if count != COUNT:
            raise ValueError(f'Not enough disjoint images in {ds}')
    plan = dict(protocol=SALT, archives=ARCHIVES, inventory=inventory, old_rgb_sha256=HISTORY_SHA,
                excluded=excluded, selection='SHA256(salt:dataset:member), ascending; no quality filter',
                screening='exact decoded RGB vs 965 historical images; dHash Hamming <=4 within new set only',
                source_code_sha256=file_sha(Path(__file__)), pillow=PIL_VERSION, images=selected)
    (out/'sources.json').write_text(json.dumps(plan, sort_keys=True, indent=2)+'\n')
    return plan


def verify(folder, expected_sha=None):
    path = folder/'sources.json'
    if expected_sha and file_sha(path) != expected_sha:
        raise ValueError('Confirmation manifest changed')
    plan = json.loads(path.read_bytes())
    if plan['protocol'] != SALT or plan['old_rgb_sha256'] != HISTORY_SHA:
        raise ValueError('Incorrect selection or exclusion protocol')
    images = plan['images']
    if len(images) != 2*COUNT or len({s['rgb_sha256'] for s in images}) != len(images):
        raise ValueError('Incomplete or duplicate confirmation set')
    for i, row in enumerate(images):
        ds = list(ARCHIVES)[i//COUNT]
        if (row['dataset'], row['name'], row['seed']) != (ds, f'{ds}_{i%COUNT:02d}.png', 40000+i):
            raise ValueError('Unexpected image name, stratum or seed')
        with Image.open(folder/ds/row['name']) as im:
            if (im.format != 'PNG' or im.mode != 'RGB' or list(im.size) != [row['width'], row['height']]
                    or [0, 0, *im.size] != row['crop_xywh'] or identity(im) != row['rgb_sha256']):
                raise ValueError(f"Changed confirmation source: {row['name']}")
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bsds', required=True, type=Path)
    parser.add_argument('--mobile', required=True, type=Path)
    parser.add_argument('--split', type=Path, default=ROOT/'.local_env/onedc-exp/div2k_kodak_split.json')
    parser.add_argument('--protocol', type=Path, default=ROOT/'outputs/results/stage38-audit-9dfa86d8/protocol.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    seen = history(args.split, args.protocol)
    plan = prepare({'BSDS500': args.bsds, 'CLICMobile': args.mobile}, seen, args.out)
    images = verify(args.out)
    print(f"{len(images)} sources, {len(plan['excluded'])} exclusions, sources.json SHA256 {file_sha(args.out/'sources.json')}")


if __name__ == '__main__':
    main()
