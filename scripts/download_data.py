"""Download the HYDICE Washington DC Mall image (dc.tif) into data/.

Primary copy: Purdue MultiSpec "Hyperspectral Images" page (Larry Biehl, Purdue)
    https://engineering.purdue.edu/~biehl/MultiSpec/hyperspectral.html
This script uses the Hugging Face mirror, which can be downloaded without a form:
    https://huggingface.co/datasets/danaroth/washington_dc_mall
If the download fails, get dc.tif from either page in a browser and put it in data/.

Usage:  python scripts/download_data.py
"""
import os
import sys
import urllib.request

URL = "https://huggingface.co/datasets/danaroth/washington_dc_mall/resolve/main/dc.tif"
DEST = os.path.join("data", "dc.tif")


def main():
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DEST):
        print("downloading dc.tif (~150 MB) ...", flush=True)
        try:
            urllib.request.urlretrieve(URL, DEST)
        except Exception as e:  # noqa: BLE001
            if os.path.exists(DEST):
                os.remove(DEST)
            sys.exit(f"download failed ({e}).\nDownload dc.tif by hand from "
                     "https://engineering.purdue.edu/~biehl/MultiSpec/hyperspectral.html "
                     "and save it as data/dc.tif")
    import tifffile

    shape = tifffile.imread(DEST).shape
    if 191 not in shape:
        sys.exit(f"{DEST} has shape {shape}; expected 191 bands x 1208 x 307")
    print(f"{DEST} OK, shape {shape}")


if __name__ == "__main__":
    main()
