"""
Utility script to download MobileNet-SSD Caffe Deep Learning Model files.
Note: If not downloaded, the surveillance system automatically uses the
built-in OpenCV HOG Person Detector with zero external files required.
"""
import os
import urllib.request
import sys

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

PROTOTXT_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
CAFFEMODEL_URL = "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel"

PROTOTXT_PATH = os.path.join(MODEL_DIR, "MobileNetSSD_deploy.prototxt")
CAFFEMODEL_PATH = os.path.join(MODEL_DIR, "MobileNetSSD_deploy.caffemodel")

def download_file(url, target_path, name):
    if os.path.exists(target_path) and os.path.getsize(target_path) > 1000:
        print(f"[OK] {name} already exists at {target_path}")
        return True

    print(f"[*] Downloading {name} from {url}...")
    try:
        def reporthook(blocknum, blocksize, totalsize):
            readsofar = blocknum * blocksize
            if totalsize > 0:
                percent = readsofar * 1e2 / totalsize
                s = f"\r   Progress: {percent:5.1f}% ({readsofar / (1024*1024):.2f} MB / {totalsize / (1024*1024):.2f} MB)"
                sys.stderr.write(s)
                sys.stderr.flush()

        urllib.request.urlretrieve(url, target_path, reporthook)
        print(f"\n[OK] Downloaded {name} successfully.")
        return True
    except Exception as e:
        print(f"\n[!] Warning: Failed to download {name}: {e}")
        print("    No worries! AegisGuard will automatically use the built-in OpenCV HOG Person Detector.")
        if os.path.exists(target_path):
            try:
                os.remove(target_path)
            except Exception:
                pass
        return False

def main():
    print("=" * 60)
    print("  MobileNet-SSD Deep Learning Model Downloader")
    print("=" * 60)
    p_ok = download_file(PROTOTXT_URL, PROTOTXT_PATH, "MobileNetSSD Prototxt")
    c_ok = download_file(CAFFEMODEL_URL, CAFFEMODEL_PATH, "MobileNetSSD Caffe Model")
    if p_ok and c_ok:
        print("\n[SUCCESS] MobileNet-SSD Deep Learning model is ready to use!")
    else:
        print("\n[INFO] Built-in OpenCV HOG Detector is active and ready.")

if __name__ == '__main__':
    main()
