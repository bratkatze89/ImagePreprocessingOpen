import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, img_as_float
from tkinter import Tk
from tkinter.filedialog import askopenfilename


def gray_world_white_balance(img):
    """Einfacher Weißabgleich nach dem Gray-World-Prinzip."""
    img = img_as_float(img)
    # Mittelwerte pro Kanal bestimmen
    mean_r = np.mean(img[..., 0])
    mean_g = np.mean(img[..., 1])
    mean_b = np.mean(img[..., 2])
    mean_gray = (mean_r + mean_g + mean_b) / 3
    # Kanäle so skalieren, dass sie denselben Durchschnittswert haben
    img_balanced = img.copy()
    img_balanced[..., 0] *= mean_gray / mean_r
    img_balanced[..., 1] *= mean_gray / mean_g
    img_balanced[..., 2] *= mean_gray / mean_b
    return np.clip(img_balanced, 0, 1)


def normalize_color(img):
    """Alternative Farbnormalisierung (L2-Norm-basiert)."""
    img = img_as_float(img)
    norm = np.sqrt(np.sum(img ** 2, axis=-1, keepdims=True))
    img_normalized = img / (norm + 1e-6)
    return np.clip(img_normalized, 0, 1)


# === Bild über Dateidialog laden ===
Tk().withdraw()
image_path = askopenfilename(
    title="Wähle ein Farbbild aus",
    filetypes=[("Bilder", "*.png;*.jpg;*.jpeg;*.tif;*.bmp")]
)
if not image_path:
    raise ValueError("Kein Bild ausgewählt!")

# === Bild laden ===
img = io.imread(image_path)
if img.ndim == 2:  # Falls Graustufenbild
    raise ValueError("Dieses Beispiel benötigt ein Farbbild (RGB).")

img = img_as_float(img)

# === Farbkorrektur durchführen ===
img_grayworld = gray_world_white_balance(img)
img_norm = normalize_color(img)

# === Ergebnisse anzeigen ===
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
titles = ["Original", "Gray-World White Balance", "Color Normalized"]

for ax, image, title in zip(axes, [img, img_grayworld, img_norm], titles):
    ax.imshow(np.clip(image, 0, 1))
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()
