"""Save still frames of an example, for looking at the shape.

Run with:  uv run python scripts/stills.py common_envelope 0.3 0.5 0.7
Writes ``media/images/still_<example>_<progress>.png``.
"""

import importlib.util
import sys
from pathlib import Path

from manim import Scene, config

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    """Import an example module by path."""
    path = ROOT / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "common_envelope"
    progresses = [float(a) for a in sys.argv[2:]] or [0.5]
    mod = load(name)
    # An example may build its system in a helper or at module level.
    system = mod.build_system() if hasattr(mod, "build_system") else mod.SYSTEM

    for progress in progresses:

        class Still(Scene):
            def construct(self, progress=progress):
                self.camera.background_color = "#0b0d12"
                # An example that exposes ``build_view`` styles its own view;
                # use it, so the still shows what the animation shows.
                view = mod.build_view(system) if hasattr(mod, "build_view") else mod.SystemView(system)
                # Zoom in on the binary: the default fit shows the whole orbit,
                # which is too small to judge the shape.
                view.unit = view.unit * 2.5
                view.progress.set_value(progress)
                view.refresh()
                view.add_to(self)

        config.quality = "high_quality"
        config.disable_caching = True
        config.save_last_frame = True
        config.write_to_movie = False
        Still().render()
        # manim names the still after the scene, the renderer and its own
        # version, so find it rather than spelling the version out.
        images = ROOT / "media" / "images"
        src = max(images.glob("Still_*.png"), key=lambda p: p.stat().st_mtime)
        dst = images / f"still_{name}_{progress:.2f}.png"
        dst.write_bytes(src.read_bytes())
        print(f"wrote {dst}")


if __name__ == "__main__":
    main()
