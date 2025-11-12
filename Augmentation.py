import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, transform, util, exposure, img_as_float
from tkinter import Tk
from tkinter.filedialog import askopenfilename

rng = np.random.default_rng()

# === Hilfsfunktionen ===
def random_rotation(image, angle_range=(-25, 25)):
    angle = rng.uniform(*angle_range)
    return transform.rotate(image, angle, mode='reflect')

def random_flip(image):
    if rng.random() > 0.5:
        return np.fliplr(image)
    return image

def random_zoom(image, zoom_range=(0.8, 1.2)):
    zoom_factor = rng.uniform(*zoom_range)
    h, w = image.shape[:2]
    # Bild skalieren
    image_zoomed = transform.rescale(image, zoom_factor, channel_axis=-1, mode='reflect', anti_aliasing=True)
    # Bild auf Originalgröße zuschneiden oder auffüllen
    if zoom_factor < 1:
        pad_h = (h - image_zoomed.shape[0]) // 2
        pad_w = (w - image_zoomed.shape[1]) // 2
        image_zoomed = np.pad(image_zoomed,
                              ((pad_h, h - image_zoomed.shape[0] - pad_h),
                               (pad_w, w - image_zoomed.shape[1] - pad_w),
                               (0, 0)),
                              mode='reflect')
    else:
        start_h = (image_zoomed.shape[0] - h) // 2
        start_w = (image_zoomed.shape[1] - w) // 2
        image_zoomed = image_zoomed[start_h:start_h + h, start_w:start_w + w, :]
    return image_zoomed

def random_brightness(image, gain_range=(0.7, 1.3)):
    gain = rng.uniform(*gain_range)
    return np.clip(image * gain, 0, 1)

def random_noise(image, var=0.002):
    return util.random_noise(image, var=var)

# === Bild über Dateidialog laden ===
Tk().withdraw()
image_path = askopenfilename(
    title="Wähle ein Bild aus",
    filetypes=[("Bilder", "*.png;*.jpg;*.jpeg;*.tif;*.bmp")]
)
if not image_path:
    raise ValueError("Kein Bild ausgewählt!")

# === Bild laden und vorbereiten ===
img = io.imread(image_path)
if img.ndim == 2:
    img = color.gray2rgb(img)
img = img_as_float(img)

# === Verschiedene Augmentierungen anwenden ===
augmentations = {
    "Original": img,
    "Rotated": random_rotation(img),
    "Flipped": random_flip(img),
    "Zoomed": random_zoom(img),
    "Brightened": random_brightness(img),
    "Noisy": random_noise(img)
}

# === Ergebnisse anzeigen ===
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes = axes.ravel()

for ax, (title, image) in zip(axes, augmentations.items()):
    ax.imshow(np.clip(image, 0, 1))
    ax.set_title(title)
    ax.axis('off')

plt.tight_layout()
plt.show()
