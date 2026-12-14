"""Kaggle CPU archive audit. Only filenames and image metadata are exported."""
import collections
import io
import json
from pathlib import Path
import urllib.request
import zipfile
from PIL import Image

ROOT = "https://bridge.inu.ac.kr"
FILE = "/dataset/94b26dfc-6244-445a-82d0-b1bce98fa973/resource/831fd3f2-9099-44f5-b632-91f8abdd52d2/download/ati_semiconductor_scratch_segmentation_dataset.zip"


def main():
    attempts = []
    for prefix in ("", "/en_GB", "/ne"):
        try:
            with urllib.request.urlopen(ROOT + prefix + FILE, timeout=30) as r:
                raw = r.read(32 * 1024**2 + 1)
            if len(raw) > 32 * 1024**2:
                raise ValueError("archive exceeds audit download limit")
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                entries = [p for p in archive.namelist() if not p.endswith("/")]
                images = {}
                for path in entries:
                    if Path(path).suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif"):
                        kind = str(Path(path).parent)
                        if kind not in images:
                            with archive.open(path) as fd, Image.open(fd) as im:
                                images[kind] = dict(file=path, shape=im.size, mode=im.mode,
                                    metadata_keys=sorted(im.info))
                report = dict(url=ROOT + prefix + FILE, n=len(entries),
                              folders=dict(collections.Counter(str(Path(p).parent) for p in entries)),
                              sample_metadata=images, filenames=entries[:50])
            break
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            attempts.append(dict(url=ROOT + prefix + FILE, error=str(exc)))
    else:
        report = dict(attempts=attempts)
    Path("archive_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
