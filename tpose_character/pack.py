"""The playable package: web template + character files -> folder and zip."""
import base64, io, json, re, shutil, zipfile
from pathlib import Path
from PIL import Image
from .rig import ANIMS, Rig
from .sprites import CELL, DIRS, GROUND, SCALE

WEB = Path(__file__).with_name('web')


def pack(folder, name, out=None, log=print):
    """folder holds character.glb, sheets/ and rig.pkl. Returns the path of the zip."""
    f = Path(folder); slug = re.sub(r'[^A-Za-z0-9_-]+', '-', name).strip('-').lower() or 'character'; w = f / 'web'; shutil.copytree(WEB, w, dirs_exist_ok=True); leg = Rig.load(f / 'rig.pkl').J['hip'][1]
    anims = {a: {'frames': n} for a, n in ANIMS.items()}; anims['idle']['fps'] = 4; anims['walk']['stride'] = round(2.27 * leg, 3); anims['run']['stride'] = round(4.2 * leg, 3)      # way per cycle in body heights
    d = {'cell': CELL, 'dirs': DIRS, 'scale': SCALE, 'ground': GROUND, 'anims': anims}; (w / 'sheets').mkdir(exist_ok=True); (w / 'sheets/sheets.json').write_text(json.dumps(d, indent=2))
    for a, v in anims.items():
        shutil.copy(f / f'sheets/{a}.png', w / f'sheets/{a}.png'); b = io.BytesIO(); Image.open(f / f'sheets/{a}.png').save(b, 'WEBP', quality=90, exact=True); v['image'] = 'data:image/webp;base64,' + base64.b64encode(b.getvalue()).decode()
    (w / 'character.js').write_text('window.CHARACTER = ' + json.dumps(d) + ';\n'); shutil.copy(f / 'character.glb', w / 'character.glb'); (w / 'character-3d.js').write_text('window.CHARACTER_GLB = "' + base64.b64encode((f / 'character.glb').read_bytes()).decode() + '";\n')
    z = Path(out or f / f'{slug}.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(w.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts: zf.write(p, Path(slug) / p.relative_to(w))
    log('zip', z.name, round(z.stat().st_size / 1e6, 1), 'MB'); return str(z)
