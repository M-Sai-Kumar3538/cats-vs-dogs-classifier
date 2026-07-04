import os
import time
import urllib.request

BASE = "https://raw.githubusercontent.com/laxmimerit/dog-cat-full-dataset/master/data/train"
TARGET_PER_CLASS = 150
MAX_TIME_SECONDS = 300  # hard 5-minute cutoff

def download_class(label, target_dir):
    os.makedirs(target_dir, exist_ok=True)
    count = 0
    idx = 1
    start = time.time()
    while count < TARGET_PER_CLASS:
        if time.time() - start > MAX_TIME_SECONDS:
            print(f"Time limit hit for {label}, stopping at {count} images.")
            break
        url = f"{BASE}/{label}s/{label}.{idx}.jpg"
        out_path = os.path.join(target_dir, f"{label}.{idx}.jpg")
        try:
            urllib.request.urlretrieve(url, out_path)
            # verify it's a real file, not an HTML error page
            if os.path.getsize(out_path) < 500:
                os.remove(out_path)
            else:
                count += 1
                if count % 25 == 0:
                    print(f"{label}: {count}/{TARGET_PER_CLASS} downloaded")
        except Exception:
            if os.path.exists(out_path):
                os.remove(out_path)
        idx += 1
        if idx > TARGET_PER_CLASS * 3:  # safety cap on attempts
            break
    print(f"{label}: finished with {count} images")
    return count

if __name__ == "__main__":
    overall_start = time.time()
    cat_count = download_class("cat", "data_real/train/cats")
    dog_count = download_class("dog", "data_real/train/dogs")
    print(f"\nTotal time: {time.time() - overall_start:.1f}s")
    print(f"Cats: {cat_count}, Dogs: {dog_count}")