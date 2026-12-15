#!/usr/bin/env python3
"""Lock an asset set's build environment: python3 lock.py <set>

Resolves <set>/requirements.in inside the Dockerfile's pinned base image, downloads the
linux/amd64 wheels pip picks, and writes <set>/requirements.txt with each wheel's sha256.
Only the wheels the build installs are hashed, so this stays a few hundred MB, not every
platform's torch. Needs Docker and network access. Standard library only.
"""
import hashlib
import os
import re
import subprocess
import sys
import tempfile

root = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1] if len(sys.argv) == 2 else sys.exit(__doc__)
folder = os.path.join(root, name)
base = re.search(r'^FROM (\S+)', open(os.path.join(folder, 'Dockerfile')).read(), re.M).group(1)
index = re.findall(r'^--extra-index-url \S+', open(os.path.join(folder, 'requirements.in')).read(), re.M)

with tempfile.TemporaryDirectory() as tmp:
    box = subprocess.run(['docker', 'create', '--platform', 'linux/amd64', base, 'sh', '-c',
                          'pip download -q --disable-pip-version-check --only-binary=:all: -d /wheels -r /requirements.in'],
                         check=True, capture_output=True, text=True).stdout.strip()
    try:
        subprocess.run(['docker', 'cp', os.path.join(folder, 'requirements.in'), f'{box}:/requirements.in'], check=True)
        subprocess.run(['docker', 'start', '-a', box], check=True)
        subprocess.run(['docker', 'cp', f'{box}:/wheels', tmp], check=True)
    finally:
        subprocess.run(['docker', 'rm', '-f', box], check=True, capture_output=True)
    lines = [f'# Locked from requirements.in by `python3 lock.py {name}` for linux/amd64 in the Dockerfile\'s base image.',
             '# Install with --require-hashes.', *index, '']
    wheels = os.path.join(tmp, 'wheels')
    for wheel in sorted(os.listdir(wheels), key=str.lower):
        project, version = wheel.split('-')[:2]
        digest = hashlib.sha256(open(os.path.join(wheels, wheel), 'rb').read()).hexdigest()
        lines.append(f"{project.lower().replace('_', '-')}=={version} \\\n    --hash=sha256:{digest}")
open(os.path.join(folder, 'requirements.txt'), 'w').write('\n'.join(lines) + '\n')
print(f'{name}/requirements.txt: {len(lines) - len(index) - 3} packages')
