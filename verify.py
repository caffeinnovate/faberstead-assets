#!/usr/bin/env python3
"""Rebuild a published asset set and check it, byte for byte, against its provenance and release.

    python3 verify.py lookup-check-v4 [--inputs DIR] [--keep-image]
    python3 verify.py lookup-check-v4 --retrained model.pt [--train-data train.jsonl]

1. Gathers the export inputs listed in <set>/provenance.json, from --inputs DIR if a file of
   that name is there, otherwise from its recorded URL, and stops if any sha256 differs.
2. Builds <set>/Dockerfile (pinned base image, hash-locked packages) and runs the export in it
   with no network.
3. Compares each output's sha256 with provenance.json, and asks GitHub which digest the release
   serves for it, so a replaced release asset is caught too.
With --retrained, it instead checks that a retrained model.pt is equivalent to the published one
(see <set>/equivalence.py). Needs Docker and python3; network for downloads and the release check.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = 'caffeinnovate/faberstead-assets'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def gather(inputs, source, dest):
    for name, want in inputs.items():
        target = os.path.join(dest, name)
        local = source and os.path.join(source, name)
        if local and os.path.exists(local):
            shutil.copyfile(local, target)
        elif want.get('url'):
            urllib.request.urlretrieve(want['url'], target)
        else:
            sys.exit(f'{name} has no recorded URL: pass --inputs with a directory that holds it')
        got = sha256(target)
        if got != want['sha256']:
            sys.exit(f'{name}: sha256 {got}, provenance.json records {want["sha256"]}')
        print(f'input  {name:22} {got}  ok')


def docker(*args, **kw):
    return subprocess.run(['docker', *args], check=True, **kw)


def released_digests(tag):
    with urllib.request.urlopen(f'https://api.github.com/repos/{REPO}/releases/tags/{tag}') as r:
        return {a['name']: (a.get('digest') or '').removeprefix('sha256:') for a in json.load(r)['assets']}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('set')
    p.add_argument('--inputs', help='directory holding inputs that have no URL yet, or local copies')
    p.add_argument('--keep-image', action='store_true', help='keep the build image afterwards')
    p.add_argument('--retrained', help='a retrained model.pt to check for equivalence')
    p.add_argument('--train-data', help='a local train.jsonl for --retrained (default: the release\'s)')
    a = p.parse_args()
    folder = os.path.join(ROOT, a.set)
    prov = json.load(open(os.path.join(folder, 'provenance.json')))
    image = f'faberstead-assets-{a.set}:verify'
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        inputs, out = os.path.join(tmp, 'inputs'), os.path.join(tmp, 'out')
        os.mkdir(inputs)
        gather(prov['export']['inputs'], a.inputs, inputs)
        docker('build', '--platform', 'linux/amd64', '-q', '-t', image, folder, stdout=subprocess.DEVNULL)
        try:
            if a.retrained:
                shutil.copyfile(a.retrained, os.path.join(inputs, 'retrained.pt'))
                if a.train_data:
                    shutil.copyfile(a.train_data, os.path.join(inputs, 'train.jsonl'))
                else:
                    gather({'train.jsonl': prov['training']['data']['train.jsonl']}, a.inputs, inputs)
                run = ['run', '--rm', '--network', 'none', '-v', f'{inputs}:/inputs:ro', '-v',
                       f'{os.path.join(folder, "equivalence.py")}:/opt/equivalence.py:ro', '--entrypoint', 'python',
                       image, '/opt/equivalence.py', '/inputs', '/inputs/retrained.pt', '/inputs/train.jsonl']
                return subprocess.run(['docker', *run]).returncode
            # Copy the output out of the container rather than bind-mount it, so file ownership
            # works the same under rootful and rootless Docker.
            box = docker('create', '--network', 'none', '-v', f'{inputs}:/inputs:ro', image, '/inputs', '/out',
                         capture_output=True, text=True).stdout.strip()
            try:
                docker('start', '-a', box, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                docker('cp', f'{box}:/out', tmp)
            finally:
                docker('rm', '-f', box, capture_output=True)
        finally:
            if not a.keep_image:
                docker('rmi', image, capture_output=True)
        released = released_digests(a.set)
        for name, want in prov['outputs'].items():
            got = sha256(os.path.join(out, name))
            ok = got == want['sha256'] == released.get(name)
            failed |= not ok
            print(f'output {name:22} {got}  {"ok" if ok else "MISMATCH"}'
                  + ('' if ok else f'\n  provenance.json {want["sha256"]}\n  release         {released.get(name)}'))
    print('rebuild matches the release' if not failed else 'rebuild differs from the release')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
