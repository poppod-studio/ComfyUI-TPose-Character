"""python -m tpose_character check sheet.png folder                 split the sheet and check the T-pose
python -m tpose_character build folder shape.glb materials.glb [--name N] [--faces 24000] [--texture 2048] [--no-game]"""
import argparse, sys
from . import sheet

if __name__ == '__main__':
    a = argparse.ArgumentParser(prog='tpose_character', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = a.add_subparsers(dest='cmd', required=True)
    c = s.add_parser('check'); c.add_argument('image'); c.add_argument('folder')
    b = s.add_parser('build'); [b.add_argument(x) for x in ('folder', 'shape', 'materials')]; b.add_argument('--name', default='character'); b.add_argument('--faces', type=int, default=24000); b.add_argument('--texture', type=int, default=2048); b.add_argument('--no-game', action='store_true'); o = a.parse_args()
    if o.cmd == 'check':
        from PIL import Image
        try: r, warn = sheet.prepare(Image.open(o.image).convert('RGB'), o.folder)
        except sheet.NotTPose as e: sys.exit(f'not a usable T-pose sheet: {e}')
        print('OK, arm span', r['span']); print(*warn, sep='\n')
    else:
        from .build import build
        build(o.folder, o.shape, o.materials, None, o.faces, o.texture, o.name, sprites=not o.no_game)
        if not o.no_game:
            from .pack import pack
            from .sprites import sheets
            sheets(o.folder); pack(o.folder, o.name)
