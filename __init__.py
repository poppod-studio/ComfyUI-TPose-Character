"""ComfyUI-TPose-Character: one T-pose sheet (front, side, back) -> rigged, animated GLB + sprites + playable three.js zip."""
try:
    from comfy_api.latest import ComfyExtension
except ImportError:  # outside ComfyUI (tests, command line)
    ComfyExtension = None

if ComfyExtension is not None:
    from .nodes import NODES

    class TPoseCharacterExtension(ComfyExtension):
        async def get_node_list(self):
            return NODES

    async def comfy_entrypoint():
        return TPoseCharacterExtension()
