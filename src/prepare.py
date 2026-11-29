import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not (ROOT / "brain_tumor_mri").exists():
    ROOT = ROOT.parent          # script is inside src\

SRC = ROOT / "brain_tumor_mri"
DST = ROOT / "dataset"
MAP = {"notumor": "no_tumor", "glioma": "tumor",
       "meningioma": "tumor", "pituitary": "tumor"}

if not SRC.exists():
    raise SystemExit(f"Folder not found: {SRC}")

count = 0
for src_name, dst_name in MAP.items():
    out = DST / dst_name
    out.mkdir(parents=True, exist_ok=True)
    for folder in SRC.rglob(src_name):
        if folder.is_dir():
            for f in folder.iterdir():
                if f.is_file():
                    shutil.copy(f, out / f"{folder.parent.name}_{src_name}_{f.name}")
                    count += 1

print("Copied", count, "images")

if count == 0:
    print("Nothing matched. First items inside", SRC)
    for p in list(SRC.rglob("*"))[:15]:
        print("  ", p.relative_to(SRC))