"""Kiểm bộ bàn giao bằng Python chuẩn, không cần nguồn ZIP hoặc thư viện train."""

import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    sha=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):sha.update(chunk)
    return sha.hexdigest()


def verify(root):
    root=Path(root).resolve()
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=root/'manifest.json'}
    if actual!=set(manifest['files']):raise ValueError('Thiếu/thừa file so với manifest')
    for name,expected in manifest['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError('Đường dẫn vượt thư mục dataset')
        if digest(path)!=expected:raise ValueError('Checksum sai: '+name)
    encoded=json.dumps(manifest['files'],sort_keys=True,ensure_ascii=False).encode()
    if hashlib.sha256(encoded).hexdigest()!=manifest['content_fingerprint']:
        raise ValueError('Fingerprint không khớp')
    records=[json.loads(line) for line in (root/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    seen={key:{} for key in ('sample_id','group_id','text','image_sha256','image_pixel_sha256','crop_pixel_sha256')}
    det=set();rec=set()
    for row in records:
        split=row['split']
        for key,values in seen.items():
            if row[key] in values and values[row[key]]!=split:raise ValueError('Giao split: '+key)
            values[row[key]]=split
        if row['det_image'] in det or not row['det_image'].startswith(split+'/det/images/'):
            raise ValueError('Liên kết DET lặp/sai split')
        det.add(row['det_image'])
        if len(row['rec_images'])!=len(row['objects']):raise ValueError('Sai số REC')
        for name in row['rec_images']:
            if name in rec or not name.startswith(split+'/rec/images/'):raise ValueError('Liên kết REC lặp/sai split')
            rec.add(name)
    if det|rec!={name for name in actual if name.endswith('.jpg')}:raise ValueError('Ảnh mồ côi')
    if (root/'pixel_inventory.json').is_file():
        inventory=json.loads((root/'pixel_inventory.json').read_text(encoding='utf-8'))['images']
        locations={};splits={r['sample_id']:r['split'] for r in records}
        if {r['sample_id'] for r in inventory}!=set(splits):raise ValueError('Pixel inventory thiếu/thừa ảnh')
        for row in inventory:
            split=splits[row['sample_id']]
            for value in row['hashes']:
                if value in locations and locations[value]!=split:raise ValueError('Có ảnh trùng pixel khác split')
                locations[value]=split
    for split in ('train','val','test'):
        for branch in ('det','rec'):
            lines=(root/split/branch/f'{branch}_labels.txt').read_text(encoding='utf-8').splitlines()
            expected={r['det_image']:r['objects'] for r in records if r['split']==split} if branch=='det' else {
                name:obj['transcription'] for r in records if r['split']==split for name,obj in zip(r['rec_images'],r['objects'])}
            read={}
            for line in lines:
                name,label=line.split('\t',1);name=f'{split}/{branch}/{name}'
                if name in read:raise ValueError('Lặp nhãn')
                read[name]=json.loads(label) if branch=='det' else label
            if read!=expected:raise ValueError('Nhãn không khớp recipe: '+split+'/'+branch)
    return {'integrity_verified':True,'det_images':len(det),'rec_images':len(rec),
            'split_summary':manifest['split_summary'],'content_fingerprint':manifest['content_fingerprint'],
            'note':'Đã kiểm checksum/cấu trúc/liên kết. Kiểm pixel và tái tạo từ nguồn đã chạy trước đóng gói; lệnh portable này không xác minh lại GT bằng mắt.'}


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    print(json.dumps(verify(root),ensure_ascii=False,indent=2))
