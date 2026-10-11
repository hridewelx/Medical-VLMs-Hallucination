"""What every later stage needs: the frozen battery (re-verified) and the image paths."""
from __future__ import annotations

from .battery import read_battery
from .images import read_image_paths


def load_inputs(cfg, paths, need_images=True):
    items, subs, man = read_battery(paths)
    img_paths = read_image_paths(paths) if need_images else {}
    if need_images and not cfg.require_full_images:
        before = len(items)
        items = [it for it in items if it["image_key"] in img_paths]
        print(f"require_full_images=false: using {len(items)}/{before} items that have an image")
    return items, subs, man, img_paths
