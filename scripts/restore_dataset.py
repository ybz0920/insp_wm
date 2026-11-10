"""Reassemble the committed V8 dataset parts, safely extract and verify every file."""
from pathlib import Path
import argparse,hashlib,json,shutil,tarfile
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    base=ROOT/'data_archives';manifest=json.loads((base/'dataset_manifest.json').read_text())
    expected=manifest['files_sha256']
    if not args.verify_only:
        archive=base/manifest['archive_name'];tmp=archive.with_suffix('.tmp')
        with tmp.open('wb') as output:
            for item in manifest['parts']:
                p=base/item['name'];assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],p
                with p.open('rb') as source:shutil.copyfileobj(source,output)
        assert sha(tmp)==manifest['archive_sha256'],'Archive checksum mismatch'
        tmp.replace(archive)
        with tarfile.open(archive,'r:gz') as tar:
            members=tar.getmembers()
            assert len(members)==len(expected) and {m.name for m in members}==set(expected)
            for member in members:
                destination=(ROOT/member.name).resolve()
                assert ROOT in destination.parents and member.isfile(),member.name
                assert member.name in expected
                if destination.exists():
                    assert sha(destination)==expected[member.name],f'Refusing to overwrite changed file: {destination}'
                    continue
                destination.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(member) as source,destination.open('wb') as output:shutil.copyfileobj(source,output)
    for name,digest in expected.items():
        p=ROOT/name
        assert p.is_file(),f'Missing {name}; run python scripts/restore_dataset.py first'
        assert sha(p)==digest,f'Checksum mismatch: {name}'
    print(json.dumps({'status':'passed','files':len(expected),'splits':manifest['splits']},indent=2))
if __name__=='__main__':main()
