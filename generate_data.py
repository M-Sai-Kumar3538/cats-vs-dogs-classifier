import os
import random
from PIL import Image, ImageDraw

random.seed(42)

def make_cat(size=224):
    bg = random.choice([(240, 220, 190), (230, 200, 160), (250, 235, 210)])
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    cx, cy = size // 2 + random.randint(-20, 20), size // 2 + random.randint(-20, 20)
    r = random.randint(50, 70)
    face_color = random.choice([(200, 150, 100), (180, 120, 80), (220, 180, 140)])
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=face_color)
    ear = r // 2
    d.polygon([cx - r + 10, cy - r, cx - r - 20, cy - r - 60, cx - r + 50, cy - r + 10], fill=face_color)
    d.polygon([cx + r - 10, cy - r, cx + r + 20, cy - r - 60, cx + r - 50, cy - r + 10], fill=face_color)
    for i in range(-1, 2):
        d.line([cx - r + 5, cy + i * 12, cx - r - 40, cy + i * 15], fill=(50, 50, 50), width=2)
        d.line([cx + r - 5, cy + i * 12, cx + r + 40, cy + i * 15], fill=(50, 50, 50), width=2)
    eye_r = 6
    d.ellipse([cx - 25 - eye_r, cy - 10 - eye_r, cx - 25 + eye_r, cy - 10 + eye_r], fill=(30, 100, 30))
    d.ellipse([cx + 25 - eye_r, cy - 10 - eye_r, cx + 25 + eye_r, cy - 10 + eye_r], fill=(30, 100, 30))
    return img

def make_dog(size=224):
    bg = random.choice([(200, 220, 230), (180, 200, 220), (210, 225, 235)])
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    cx, cy = size // 2 + random.randint(-20, 20), size // 2 + random.randint(-20, 20)
    rw, rh = random.randint(60, 80), random.randint(70, 90)
    face_color = random.choice([(120, 80, 50), (90, 60, 40), (150, 110, 70)])
    d.ellipse([cx - rw, cy - rh, cx + rw, cy + rh], fill=face_color)
    d.ellipse([cx - rw - 15, cy - 10, cx - rw + 25, cy + 70], fill=(70, 45, 30))
    d.ellipse([cx + rw - 25, cy - 10, cx + rw + 15, cy + 70], fill=(70, 45, 30))
    snout_w = rw // 2
    d.ellipse([cx - snout_w, cy + 10, cx + snout_w, cy + rh + 10], fill=(180, 150, 120))
    d.ellipse([cx - 8, cy + rh - 15, cx + 8, cy + rh + 1], fill=(20, 20, 20))
    eye_r = 6
    d.ellipse([cx - 25 - eye_r, cy - 20 - eye_r, cx - 25 + eye_r, cy - 20 + eye_r], fill=(30, 30, 30))
    d.ellipse([cx + 25 - eye_r, cy - 20 - eye_r, cx + 25 + eye_r, cy - 20 + eye_r], fill=(30, 30, 30))
    return img

def build_split(split, n_per_class):
    for label, fn in [("cats", make_cat), ("dogs", make_dog)]:
        out_dir = os.path.join("data", split, label)
        os.makedirs(out_dir, exist_ok=True)
        for i in range(n_per_class):
            img = fn()
            img.save(os.path.join(out_dir, f"{label}_{i}.jpg"), quality=90)
        print(f"{split}/{label}: {n_per_class} images done")

if __name__ == "__main__":
    build_split("train", 300)
    build_split("val", 60)
    print("Dataset generation complete.")