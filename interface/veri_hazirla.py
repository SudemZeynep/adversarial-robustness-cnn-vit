"""
Ara rapordaki deneylerde kullanılan 200 Imagenette resmini 'ornekler/' klasörüne indirir.
Seçim, 02_pretrained_setup.ipynb'deki load_data() ile aynıdır:
ImageFolder sırası + torch.Generator().manual_seed(0) ile her sınıftan rastgele 20 resim.
Bir kez çalıştırılır; calistir.bat klasör yoksa kendiliğinden çağırır.
"""
import os
import sys
import tarfile
import time
import urllib.request

import torch

TAM = len(sys.argv) > 1 and sys.argv[1] == "tam"        # tam boyutlu (orijinal çözünürlük) sürüm
URL = ("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz" if TAM
       else "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz")
WNIDS = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
         "n03394916", "n03417042", "n03425413", "n03445777", "n03888257"]
PER_CLASS, SEED = 20, 0
# Imagenette2 doğrulama kümesindeki sınıf başına resim sayıları (hepsi okununca indirme durur)
VAL_COUNTS = {"n01440764": 387, "n02102040": 395, "n02979186": 357, "n03000684": 386,
              "n03028079": 409, "n03394916": 394, "n03417042": 389, "n03425413": 419,
              "n03445777": 399, "n03888257": 390}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ornekler_tam" if TAM else "ornekler")


def download(url, path):
    """Arşivi diske indirir; bağlantı koparsa kaldığı yerden devam eder."""
    for attempt in range(30):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = have + int(resp.headers.get("Content-Length", 0))
                if have and resp.status != 206:          # sunucu devam etmeyi desteklemiyorsa baştan
                    have, mode = 0, "wb"
                else:
                    mode = "ab"
                with open(path, mode) as f:
                    t0, last = time.time(), have
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        if have - last >= 50 << 20:
                            print(f"  {have / 2**20:.0f} / {total / 2**20:.0f} MB "
                                  f"({(have - last) / 2**20 / (time.time() - t0):.1f} MB/s)")
                            t0, last = time.time(), have
            if total and have >= total:
                return
        except Exception as e:
            print(f"  Bağlantı koptu ({e}); {attempt + 1}. kez yeniden deneniyor...")
            time.sleep(5)
    raise RuntimeError("İndirme tamamlanamadı")


def main():
    found = {w: {} for w in WNIDS}
    other = set()
    archive = os.path.join(os.path.dirname(OUT), os.path.basename(URL))
    if not os.path.exists(archive + ".tamam"):
        print(f"Imagenette {'tam boyutlu (~1.5 GB)' if TAM else '320 piksel (~330 MB)'} indiriliyor...")
        download(URL, archive)
        open(archive + ".tamam", "w").write("ok")
    print("Arşiv açılıyor (doğrulama resimleri)...")
    with tarfile.open(archive, mode="r:gz") as tar:
        for m in tar:
            parts = m.name.split("/")
            is_val = len(parts) >= 2 and parts[1] == "val"
            if is_val and len(parts) == 4 and parts[2] not in found:
                other.add(parts[2])
            if is_val and len(parts) == 4 and parts[2] in found and m.isfile():
                found[parts[2]][parts[3]] = tar.extractfile(m).read()

    # 02 numaralı notebook'taki seçimle aynı: sınıf sırasıyla, ortak üreteçten randperm
    g = torch.Generator().manual_seed(SEED)
    os.makedirs(OUT, exist_ok=True)
    for w in WNIDS:
        names = sorted(found[w])                         # ImageFolder dosya sırası
        perm = torch.randperm(len(names), generator=g)[:PER_CLASS]
        d = os.path.join(OUT, w)
        os.makedirs(d, exist_ok=True)
        for i in perm.tolist():
            with open(os.path.join(d, names[i]), "wb") as f:
                f.write(found[w][names[i]])
    for w in WNIDS:
        if len(found[w]) != VAL_COUNTS[w]:
            print(f"  Uyarı: {w} sınıfında {len(found[w])} resim okundu (beklenen {VAL_COUNTS[w]})")
    if other:
        print("  Arşivde beklenmeyen doğrulama klasörleri:", sorted(other))
    if any(len(found[w]) < PER_CLASS for w in WNIDS):
        print("  Bazı sınıflar eksik; TAMAM işareti yazılmadı.")
        return
    open(os.path.join(OUT, "TAMAM.txt"), "w").write("ok")
    print(f"Tamam: {OUT} klasörüne {len(WNIDS)} sınıf x {PER_CLASS} resim kaydedildi.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Veri indirilemedi:", e)
        sys.exit(1)
