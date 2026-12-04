"""Make the MIT BEVFusion code importable without its radar-only compiled module.

mmdet3d/ops/__init__.py imports `feature_decorator`, which loads a compiled module
named feature_decorator_ext. The repository's setup.py never builds that module, so
at the last commit `import mmdet3d.ops` fails for everyone:

  ImportError: cannot import name 'feature_decorator_ext'

Only the radar encoder calls feature_decorator, and none of the lidar or camera
models use the radar encoder. This replaces the import with a function of the same
name that raises if anything ever calls it. No compiled code changes, so the image
does not need to be recompiled.

Usage: python patch_feature_decorator.py /opt/bevfusion
"""
import sys

path = sys.argv[1].rstrip("/") + "/mmdet3d/ops/__init__.py"
OLD = "from .feature_decorator import feature_decorator\n"
NEW = '''def feature_decorator(*args, **kwargs):
    raise NotImplementedError(
        "feature_decorator is radar-only and its compiled module is not built by "
        "setup.py in this repository; see step1_mit/patch_feature_decorator.py"
    )


'''

src = open(path).read()
if NEW in src:
    print("already patched:", path)
elif src.count(OLD) == 1:
    open(path, "w").write(src.replace(OLD, NEW))
    print("patched:", path)
else:
    sys.exit("expected exactly one %r in %s, found %d" % (OLD.strip(), path, src.count(OLD)))

compile(open(path).read(), path, "exec")
