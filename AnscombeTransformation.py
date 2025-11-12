import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, img_as_float
from skimage.restoration import denoise_wavelet
from skimage.util import random_noise
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# === Anscombe Transformationen ===
def generalized_anscombe_transform(x, sigma=0):
    """Verallgemeinerte Anscombe-Transformation zur Varianzstabilisierung"""
    return 2.0 * np.sqrt(np.maximum(x + (3.0/8.0) + sigma**2, 0))

def inverse_generalized_anscombe(y, sigma=0):
    """Approximate inverse der verallgemeinerten Anscombe-Transformation"""
    return (y / 2.0)**2 - (3.0 / 8.0) - sigma**2

# === Bild über Dateidialog laden ===
Tk().withdraw()
image_path = askopenfilename(
    title="Wähle ein Bild aus",
    filetypes=[("Bilder", "*.png;*.jpg;*.jpeg;*.tif;*.bmp")]
)
if not image_path:
    raise ValueError("Kein Bild ausgewählt!")

# === Bild laden & vorbereiten ===
image = io.imread(image_path)
if image.ndim == 3:
    image = color.rgb2gray(image)
image = img_as_float(image)

# === Poisson-Rauschen hinzufügen (Photonenrauschen) ===
noisy = random_noise(image, mode='poisson')

# === Anscombe-Transformation anwenden ===
transformed = generalized_anscombe_transform(noisy)

# === Wavelet-Denoising im transformierten Raum ===
denoised_transformed = denoise_wavelet(transformed, rescale_sigma=True)

# === Inverse Anscombe-Transformation ===
denoised = inverse_generalized_anscombe(denoised_transformed)

# === Ergebnisse anzeigen ===
fig, ax = plt.subplots(1, 3, figsize=(14, 5))
titles = ['Poisson Noisy Image', 'Anscombe Transform', 'Denoised (Inverse Anscombe)']
images = [noisy, transformed, denoised]

for a, img, title in zip(ax, images, titles):
    a.imshow(img, cmap='gray')
    a.set_title(title)
    a.axis('off')

plt.tight_layout()
plt.show()
