"""Make memory_cone.zip, the file that QGIS installs."""
import os
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
with zipfile.ZipFile(os.path.join(ROOT, "memory_cone.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for folder, dirs, files in os.walk(os.path.join(ROOT, "memory_cone")):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if not f.startswith(".") and not f.endswith(".pyc"):
                path = os.path.join(folder, f)
                z.write(path, os.path.relpath(path, ROOT))
print("memory_cone.zip")
