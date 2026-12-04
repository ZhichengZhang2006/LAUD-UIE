"""Remove exact cross-split EUVP overlaps before either arm starts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    manifests = root / 'formal_manifests'
    configs = root / 'formal_configs'
    hashes = {}
    reserved = {}
    revisions = {}

    def tokens(row, source, domain):
        yield ('id', domain, row['id'])
        if row.get('group'):
            yield ('group', domain, row['group'])
        for field in ('input', 'target'):
            if row.get(field):
                path = (source.parent / row[field]).resolve()
                if path not in hashes:
                    hashes[path] = digest(path)
                yield ('path', str(path))
                yield ('bytes', hashes[path])

    def process(domain, split, protected=False):
        source = manifests / domain / f'{split}.csv'
        if not source.is_file():
            raise FileNotFoundError(source)
        role = f'{domain}/{split}'
        with source.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames
            rows = list(reader)
        kept, excluded = [], []
        if not rows:
            raise ValueError(f'{role} is empty')
        for row in rows:
            row_tokens = tuple(tokens(row, source, domain))
            conflicts = [(*reserved[t], t[0], t[-1]) for t in row_tokens
                         if t in reserved and reserved[t][0] != role]
            if conflicts:
                if protected:
                    raise ValueError(f'Protected tests overlap: {role}, {row["id"]}, {conflicts}')
                excluded.append({'id': row['id'], 'matches': list(dict.fromkeys(conflicts))})
                continue
            kept.append(row)
            for token in row_tokens:
                reserved.setdefault(token, (role, row['id']))
        if not kept:
            raise ValueError(f'No isolated samples remain for {role}')
        target = source.with_name(f'{split}_isolated.csv') if excluded else source
        if excluded:
            tmp = target.with_suffix('.tmp')
            with tmp.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, columns)
                writer.writeheader()
                writer.writerows(kept)
            tmp.replace(target)
        revisions[role] = {'original': len(rows), 'kept': len(kept), 'manifest': str(target),
                           'original_sha256': digest(source), 'sha256': digest(target),
                           'excluded': excluded}
        print(f'{role}: retained {len(kept)}/{len(rows)}', flush=True)
        return target

    new_configs = {}
    for domain in ('EUVP-s', 'EUVP-d'):
        if any((root / 'runs' / 'formal' / domain).glob('*_s42/last.pt')):
            raise RuntimeError(f'{domain} already has a trained checkpoint')
        reserved.clear()
        process(domain, 'test', protected=True)
        if domain == 'EUVP-s':
            process('EUVP', 'test', protected=True)
        path = configs / f'{domain}.json'
        cfg = json.loads(path.read_text(encoding='utf-8'))
        for split in ('val', 'train'):
            cfg[split] = str(process(domain, split))
        new_configs[path] = cfg

    for path, cfg in {manifests / 'euvp_isolation.json': revisions, **new_configs}.items():
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
        tmp.replace(path)


if __name__ == '__main__':
    main()
