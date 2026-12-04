"""Source fixes the archived MIT BEVFusion code needs before it will import and run.

Radar support was added to the repository late and left these things broken for
everyone, including the lidar and camera models that do not use radar:

1. mmdet3d/ops/__init__.py imports `feature_decorator`, whose compiled module
   (feature_decorator_ext) setup.py never builds.
     ImportError: cannot import name 'feature_decorator_ext'
   Fix: a function of the same name that raises if called. Only the radar encoder
   calls it.

2. mmdet3d/models/backbones/__init__.py imports the radar encoder, which needs the
   flash_attn package. flash_attn is not in the README's requirements and its old
   releases do not build for PyTorch 1.10.
     ModuleNotFoundError: No module named 'flash_attn'
   Fix: skip the radar encoder when its imports are unavailable. Building a radar
   model then fails with a clear "RadarEncoder is not in the registry" error.

3. tools/visualize.py imports tqdm from torchpack.utils.tqdm, which the torchpack
   release on PyPI does not have.
     ModuleNotFoundError: No module named 'torchpack.utils.tqdm'
   Fix: import tqdm directly.

4. The dataset hands every frame's raw radar records to the pipeline whenever the
   info file contains them. Pipelines that do not load radar, such as the map
   segmentation one, then crash in the first step that expects radar points.
     AttributeError: 'dict' object has no attribute 'in_range_bev'
   Fix: pass the radar records on only when the pipeline has the step that loads
   them.

5. The view transforms are called with one more argument than the two used here
   accept. tools/test.py only works because the half-precision wrapper it applies
   silently drops surplus arguments; tools/visualize.py does not apply it.
     TypeError: get_cam_feats() takes 3 positional arguments but 4 were given
   Fix: let both accept and ignore the extra argument, which is what already
   happens under tools/test.py.

All of these change Python source only, so they are applied after the compile step
and the compiled layer of the image stays cached.

Usage: python patch_bevfusion.py /opt/bevfusion
"""
import sys

root = sys.argv[1].rstrip("/")

PATCHES = [
    (
        "mmdet3d/ops/__init__.py",
        "from .feature_decorator import feature_decorator\n",
        '''def feature_decorator(*args, **kwargs):
    raise NotImplementedError(
        "feature_decorator is radar-only and its compiled module is not built by "
        "setup.py in this repository; see step1_mit/patch_bevfusion.py"
    )


''',
    ),
    (
        "mmdet3d/models/backbones/__init__.py",
        "from .radar_encoder import *",
        '''try:
    from .radar_encoder import *
except ImportError as _radar_import_error:  # flash_attn is not installed
    pass
''',
    ),
    (
        "tools/visualize.py",
        "from torchpack.utils.tqdm import tqdm\n",
        "from tqdm import tqdm\n",
    ),
    (
        "mmdet3d/datasets/nuscenes_dataset.py",
        "        if data['radar'] is None:\n            data.pop('radar')\n",
        """        if data['radar'] is None:
            data.pop('radar')
        elif not any(
            type(t).__name__ == "LoadRadarPointsMultiSweeps"
            for t in getattr(getattr(self, "pipeline", None), "transforms", [])
        ):
            # No step of this pipeline turns the raw radar records into points.
            data.pop('radar')
""",
    ),
    (
        "mmdet3d/models/vtransforms/depth_lss.py",
        "    def get_cam_feats(self, x, d):\n",
        "    def get_cam_feats(self, x, d, mats_dict=None):\n",
    ),
    (
        "mmdet3d/models/vtransforms/lss.py",
        "    def get_cam_feats(self, x):\n",
        "    def get_cam_feats(self, x, mats_dict=None):\n",
    ),
    (
        # Same defect one level up: the model passes the frame metadata as a twelfth
        # argument, which BaseTransform.forward (used by the map-segmentation model)
        # does not declare. It is the last argument, so dropping it shifts nothing.
        "mmdet3d/models/vtransforms/base.py",
        "        lidar_aug_matrix,\n        **kwargs,\n    ):\n        rots = camera2ego[..., :3, :3]\n",
        "        lidar_aug_matrix,\n        metas=None,\n        **kwargs,\n    ):\n        rots = camera2ego[..., :3, :3]\n",
    ),
]

for rel, old, new in PATCHES:
    path = root + "/" + rel
    src = open(path).read()
    if new in src:
        print("already patched:", rel)
    elif src.count(old) == 1:
        src = src.replace(old, new)
        open(path, "w").write(src)
        print("patched:", rel)
    else:
        sys.exit("expected exactly one %r in %s, found %d" % (old.strip(), path, src.count(old)))
    compile(src, path, "exec")
