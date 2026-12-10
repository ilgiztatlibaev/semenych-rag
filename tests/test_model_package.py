import hashlib
import json

from desktop_rag.model_package import import_files, sha


def test_import_manifest_tracks_actual_bytes_and_does_not_change_originals(tmp_path):
    onnx = tmp_path / 'fixture.onnx'
    tokenizer = tmp_path / 'fixture.json'
    # These are manifest fixtures, not a runnable model or tokenizer.
    onnx.write_bytes(b'synthetic model bytes')
    tokenizer.write_text('{"synthetic": true}', 'utf-8')
    before = onnx.read_bytes(), tokenizer.read_bytes()
    target = tmp_path / 'package'
    manifest = import_files(target, onnx, tokenizer)
    assert manifest['files']['model.onnx'] == hashlib.sha256(before[0]).hexdigest()
    assert manifest['files']['tokenizer.json'] == hashlib.sha256(before[1]).hexdigest()
    assert (onnx.read_bytes(), tokenizer.read_bytes()) == before
    assert json.loads((target/'manifest.json').read_text('utf-8')) == manifest
    (target/'model.onnx').write_bytes(b'tampered')
    assert sha(target/'model.onnx') != manifest['files']['model.onnx']
