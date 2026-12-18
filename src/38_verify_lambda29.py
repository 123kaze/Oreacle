#!/usr/bin/env python3
"""Verify the official image-codec archive locally, optionally unpack to a NEW directory. Run with python -I."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


ZIP_SHA = '8bf9d54141ae1d081f8a4c6f23118ca12ec362835dc91f1dbf2b032497d2ea55'
EXPECTED = {
    'model.safetensors': (3714647200, '4e8a83251f97207cf734af91f0ac9618d8fc34cfe0133e04fd31063ab2e34bb0'),
    'model_1.safetensors': (1576680148, '2c4275b5b020d76e00eddc277f91ccbfcfa6ff931af524333016319e81657dc1'),
}


def verify(file, destination=None):
    if file.stat().st_size != 4913126219:
        raise ValueError('Incomplete archive')
    with file.open('rb') as src:
        if hashlib.file_digest(src, 'sha256').hexdigest() != ZIP_SHA:
            raise ValueError('Wrong archive SHA-256')
        src.seek(0)
        with ZipFile(src) as z:
            members = [i.filename for i in z.infolist() if not i.is_dir()]
            if sorted(members) != sorted('lambda2.9/'+k for k in EXPECTED):
                raise ValueError('Unexpected archive members')
            if destination is not None:
                destination.mkdir(exist_ok=False)
            files = {}
            for name, (size, expected) in EXPECTED.items():
                item = z.getinfo('lambda2.9/'+name)
                if item.file_size != size:
                    raise ValueError('Wrong expanded size')
                hasher = hashlib.sha256()
                count = 0
                with z.open(item) as stream:
                    target = None if destination is None else (destination/name).open('xb')
                    try:
                        while chunk := stream.read(8 * 1024**2):  # read through EOF, including CRC check
                            if not count:
                                n = int.from_bytes(chunk[:8], 'little')
                                if not 0 < n < len(chunk)-8 or len(json.loads(chunk[8:8+n])) < 100:
                                    raise ValueError('Invalid safetensors metadata')
                            count += len(chunk)
                            hasher.update(chunk)
                            if target is not None:
                                target.write(chunk)
                    finally:
                        if target is not None:
                            target.close()
                if count != size or hasher.hexdigest() != expected:
                    raise ValueError(f'Weight verification failed for {name}')
                if destination is not None:
                    with (destination/name).open('rb') as saved:
                        if hashlib.file_digest(saved, 'sha256').hexdigest() != expected:
                            raise ValueError('Written file verification failed')
                files[name] = dict(size=size, sha256=expected)
    manifest = dict(archive='lambda2.9.zip', archive_bytes=file.stat().st_size, archive_sha256=ZIP_SHA, files=files)
    if destination is not None:
        with (destination/'weights_manifest.json').open('x') as report:
            json.dump(manifest, report, indent=2)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--install', type=Path, help='New directory, not the archive directory')
    args = p.parse_args()
    print(json.dumps(verify(args.archive, args.install), indent=2))
