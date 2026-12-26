# PyInstaller recipe: builds ONE double-click file with Python and every library inside.
#   Windows: dist/ribprint.exe     Mac: dist/ribprint.app     Linux: dist/ribprint
# Build from the repository root:  pyinstaller packaging/ribprint.spec --noconfirm
import os
import re
import sys
from PyInstaller.utils.hooks import collect_data_files

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
with open(os.path.join(ROOT, "ribprint", "__init__.py"), encoding="utf-8") as fh:
    VERSION = re.search(r'__version__ = "([^"]+)"', fh.read()).group(1)
datas = [(os.path.join(ROOT, "ribprint", "web"), os.path.join("ribprint", "web"))]
datas += [(os.path.join(ROOT, "ribprint", "filters.ptx"), "ribprint")]
datas += [(os.path.join(ROOT, "ribprint", n), "ribprint") for n in ("anatomy.onnx", "anatomy_spine.onnx")]
datas += collect_data_files("trimesh")
# the license texts of everything packed in, shown in the app under About
sys.path.insert(0, SPECPATH)
import collect_licenses
datas += [(collect_licenses.write(ROOT, os.path.join(ROOT, "build", "about", "licenses.txt")), os.path.join("ribprint", "web"))]
hidden = ["tkinter", "tkinter.filedialog", "tkinter.messagebox", "skimage.measure", "skimage.morphology", "skimage.segmentation", "fast_simplification",
          "scipy.spatial", "scipy.ndimage", "scipy.sparse", "scipy.sparse.csgraph", "SimpleITK", "pydicom", "webview", "onnxruntime", "ribprint.app.selftest"]

a = Analysis(
    [os.path.join(SPECPATH, "ribprint_launcher.py")],
    pathex=[ROOT],
    datas=datas,
    hiddenimports=hidden,
    excludes=["matplotlib", "IPython", "pytest", "torch", "PyQt5", "PyQt6",
              "PySide2", "PySide6", "pandas", "sklearn", "notebook"],
    noarchive=False,
)
pyz = PYZ(a.pure)

if sys.platform == "darwin":
    # Mac: a normal .app bundle (one folder inside, which is how Mac apps work)
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ribprint", console=False, upx=False,
              icon=os.path.join(SPECPATH, "ribprint.icns"))
    coll = COLLECT(exe, a.binaries, a.datas, name="ribprint", upx=False)
    app = BUNDLE(coll, name="ribprint.app", icon=os.path.join(SPECPATH, "ribprint.icns"), bundle_identifier="org.ribprint.app",
                 info_plist={"NSHighResolutionCapable": True, "CFBundleShortVersionString": VERSION})
else:
    # Windows and Linux: a single file
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name="ribprint",
              console=False, upx=False, runtime_tmpdir=None,
              icon=os.path.join(SPECPATH, "ribprint.ico"))
