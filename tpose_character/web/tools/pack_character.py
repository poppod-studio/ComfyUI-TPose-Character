"""Joins sheets/*.png and character.glb into character.js and character-3d.js   (pip install pillow)
    python tools/pack_character.py
PNG: columns = frames, rows = directions (8 or 16). The numbers of every move are in sheets/sheets.json"""
import base64, io, json, pathlib
from PIL import Image
root = pathlib.Path(__file__).resolve().parent.parent
d = json.loads((root / 'sheets/sheets.json').read_text(encoding='utf-8'))
for name, a in d['anims'].items():
    im = Image.open(root / f'sheets/{name}.png').convert('RGBA')
    want = (a['frames'] * d['cell'], d['dirs'] * d['cell'])
    if im.size != want:
        raise SystemExit(f'{name}.png is {im.size}, but sheets.json says {want}')
    b = io.BytesIO(); im.save(b, 'WEBP', quality=90, exact=True)
    a['image'] = 'data:image/webp;base64,' + base64.b64encode(b.getvalue()).decode()
    print(f'{name}: {len(b.getvalue()) // 1024} KB')
(root / 'character.js').write_text('window.CHARACTER = ' + json.dumps(d) + ';\n', encoding='utf-8')
glb = root / 'character.glb'
if glb.exists():
    (root / 'character-3d.js').write_text('window.CHARACTER_GLB = "' + base64.b64encode(glb.read_bytes()).decode() + '";\n', encoding='utf-8')
    print(f'character.glb: {glb.stat().st_size // 1024} KB')
