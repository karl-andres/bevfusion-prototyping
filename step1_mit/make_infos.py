"""Create the nuScenes info files that the MIT BEVFusion configs read.

This replaces `tools/create_data.py` from the MIT repository, which at its last
commit cannot produce usable files:

1. It writes `nuscenes/nuscenes_infos_{train,val}_radar.pkl` relative to the
   current directory, while every config reads
   `data/nuscenes/nuscenes_infos_{train,val}.pkl`.
2. It never stores each frame's map location, which the map-segmentation
   pipeline needs to pick the right nuScenes map (KeyError: 'location').

The frame records themselves still come from the MIT converter's own
`_fill_trainval_infos`, so calibration, sweeps, radar and annotations are exactly
what the rest of the code expects. This script fixes the file names, adds the
location, and skips the ground-truth database, which only training uses.

Usage, from /opt/bevfusion:
  python /step/make_infos.py --root ./data/nuscenes --version v1.0-mini

  --val-only        write only the validation file
  --no-file-check   do not require the sensor files to exist yet (used to work out
                    which files to download)
  --list-files F    also write the relative path of every sensor file the
                    validation frames need, one per line, to F
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "tools"))

import mmcv  # noqa: E402
from nuscenes.nuscenes import NuScenes  # noqa: E402
from nuscenes.utils import splits  # noqa: E402

from data_converter import nuscenes_converter as conv  # noqa: E402

SPLITS = {
    "v1.0-mini": (splits.mini_train, splits.mini_val),
    "v1.0-trainval": (splits.train, splits.val),
}


class OnlyTheseSamples:
    """A view of a NuScenes object whose `sample` list holds only the given scenes.

    The MIT converter loops over `nusc.sample`, about three frames per second on a
    laptop. For the full dataset that is 34,149 frames when only the 6,019
    validation ones are wanted. Everything else, including lookups by token, goes
    to the real object, whose own tables and indexes are left untouched.
    """

    def __init__(self, nusc, scene_tokens):
        self._nusc = nusc
        self.sample = [s for s in nusc.sample if s["scene_token"] in scene_tokens]

    def __getattr__(self, name):
        return getattr(self._nusc, name)


def files_needed(infos, root):
    """Relative paths (samples/..., sweeps/...) of every file the frames reference."""
    prefix = os.path.normpath(root) + os.sep
    paths = set()

    def add(path):
        path = os.path.normpath(str(path))
        if not path.startswith(prefix):
            raise ValueError("path %r is not under dataset root %r" % (path, prefix))
        paths.add(path[len(prefix):])

    for info in infos:
        add(info["lidar_path"])
        for sweep in info["sweeps"]:
            add(sweep["data_path"])
        for cam in info["cams"].values():
            add(cam["data_path"])
        for sweeps in info["radars"].values():
            for sweep in sweeps:
                add(sweep["data_path"])
    return sorted(paths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--version", required=True, choices=sorted(SPLITS))
    ap.add_argument("--val-only", action="store_true")
    ap.add_argument("--no-file-check", action="store_true")
    ap.add_argument("--list-files")
    args = ap.parse_args()

    nusc = NuScenes(version=args.version, dataroot=args.root, verbose=True)
    train_names, val_names = SPLITS[args.version]
    token_of = {s["name"]: s["token"] for s in nusc.scene}
    train_scenes = {token_of[n] for n in train_names if n in token_of}
    val_scenes = {token_of[n] for n in val_names if n in token_of}
    print("scenes in metadata: %d | train: %d | val: %d" % (len(nusc.scene), len(train_scenes), len(val_scenes)))

    if args.no_file_check:
        # The converter calls mmcv.check_file_exist on every lidar file.
        mmcv.check_file_exist = lambda *a, **k: None

    source = OnlyTheseSamples(nusc, val_scenes) if args.val_only else nusc
    train_infos, val_infos = conv._fill_trainval_infos(
        source, train_scenes, val_scenes, False, max_sweeps=10, max_radar_sweeps=10
    )

    location_of_scene = {s["token"]: nusc.get("log", s["log_token"])["location"] for s in nusc.scene}
    for info in train_infos + val_infos:
        scene_token = nusc.get("sample", info["token"])["scene_token"]
        info["location"] = location_of_scene[scene_token]

    metadata = dict(version=args.version)
    val_path = os.path.join(args.root, "nuscenes_infos_val.pkl")
    mmcv.dump(dict(infos=val_infos, metadata=metadata), val_path)
    print("wrote %s: %d frames" % (val_path, len(val_infos)))
    if not args.val_only:
        train_path = os.path.join(args.root, "nuscenes_infos_train.pkl")
        mmcv.dump(dict(infos=train_infos, metadata=metadata), train_path)
        print("wrote %s: %d frames" % (train_path, len(train_infos)))

    locations = sorted({i["location"] for i in val_infos})
    print("val locations:", locations)

    if args.list_files:
        files = files_needed(val_infos, args.root)
        with open(args.list_files, "w") as f:
            f.write("\n".join(files) + "\n")
        by_top = {}
        for p in files:
            key = "/".join(p.split("/")[:2])
            by_top[key] = by_top.get(key, 0) + 1
        print("wrote %s: %d files needed by the validation frames" % (args.list_files, len(files)))
        for key in sorted(by_top):
            print("  %-28s %d" % (key, by_top[key]))


if __name__ == "__main__":
    main()
