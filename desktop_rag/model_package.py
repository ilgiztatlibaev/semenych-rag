"""Prepare the same checksummed public E5 package used by the source core.

No download happens at import time, during tests, or during CLI help.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

REPOSITORY = 'intfloat/multilingual-e5-small'
REVISION = '614241f622f53c4eeff9890bdc4f31cfecc418b3'
FILES = {
    'model.onnx': ('onnx/model_qint8_avx512_vnni.onnx',
        'dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88'),
    'tokenizer.json': ('tokenizer.json',
        '0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39'),
}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_manifest(directory, *, revision, variant):
    directory = Path(directory)
    files = {name: sha(directory / name) for name in FILES}
    manifest = {'repository': REPOSITORY, 'revision': revision,
                'variant': variant, 'files': files}
    pending = directory / 'manifest.json.part'
    pending.write_text(json.dumps(manifest, indent=2)+'\n', 'utf-8')
    pending.replace(directory / 'manifest.json')
    return manifest


def download(directory):
    """Explicit opt-in download of the source's pinned x86 quantized variant."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for local, (remote, expected) in FILES.items():
        destination = directory / local
        if destination.exists() and sha(destination) == expected:
            continue
        temporary = directory / (local+'.part')
        url = f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{remote}'
        try:
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as output:
                size = 0
                while block := response.read(1024*1024):
                    size += len(block)
                    if size > 600*1024*1024:
                        raise ValueError('Model file exceeds download limit')
                    output.write(block)
            if sha(temporary) != expected:
                raise ValueError('Downloaded model checksum mismatch')
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return write_manifest(directory, revision=REVISION, variant='qint8_avx512_vnni')


def import_files(directory, onnx, tokenizer):
    """Package locally supplied E5 artifacts; identity is based on actual bytes.

    Hashing establishes package consistency, not the provenance of supplied files.
    The encoder additionally checks the model's 384-dimensional output shape.
    """
    directory = Path(directory)
    incoming = {'model.onnx': Path(onnx).resolve(), 'tokenizer.json': Path(tokenizer).resolve()}
    for path in incoming.values():
        if not path.is_file():
            raise ValueError('Both model and tokenizer must be existing files')
    directory.mkdir(parents=True, exist_ok=True)
    for name, path in incoming.items():
        destination = directory / name
        if path != destination.resolve():
            shutil.copyfile(path, destination)
    return write_manifest(directory, revision='local-import', variant='user-supplied-e5')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare a checked local multilingual-e5-small ONNX package')
    parser.add_argument('command', choices=['download', 'import'])
    parser.add_argument('--directory', type=Path, default=Path('models/e5-small'))
    parser.add_argument('--onnx', type=Path, help='For import: a compatible multilingual-e5-small ONNX model')
    parser.add_argument('--tokenizer', type=Path, help='For import: its tokenizer.json')
    args = parser.parse_args(argv)
    if args.command == 'import' and not (args.onnx and args.tokenizer):
        parser.error('import requires --onnx and --tokenizer')
    manifest = (download(args.directory) if args.command == 'download'
                else import_files(args.directory, args.onnx, args.tokenizer))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
