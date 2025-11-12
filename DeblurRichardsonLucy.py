import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, restoration, img_as_float
from scipy.signal import convolve2d
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# === Hilfsfunktion zum Erstellen einer Bewegungsunschärfe (PSF) ===
def motion_blur_psf(length=15, angle=0):
    """
    Erzeugt einen linearen Bewegungsunschärfefilter (PSF).
    length: Länge der Bewegung
    angle: Winkel in Grad
    """
    psf = np.zeros((length, length))
    center = length // 2
    # Linie in der Mitte
    psf[center, :] = np.ones(length)
    # Rotation
    from skimage.transform import rotate
    psf = rotate(psf, angle, mode='reflect')
    psf /= psf.sum()
    return psf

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
if img.ndim == 3:
    img = color.rgb2gray(img)
img = img_as_float(img)

# === Bewegungsunschärfe simulieren ===
psf = motion_blur_psf(length=25, angle=15)
blurred = convolve2d(img, psf, mode='same', boundary='symm')

# === Rauschbehaftetes Bild erzeugen ===
rng = np.random.default_rng()
blurred_noisy = blurred + 0.02 * rng.standard_normal(blurred.shape)

# === Deblurring mit Richardson–Lucy-Deconvolution ===
deblurred = restoration.richardson_lucy(blurred_noisy, psf, num_iter=30)

# === Ergebnisse anzeigen ===
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(img, cmap='gray')
axes[0].set_title('Original')
axes[0].axis('off')

axes[1].imshow(blurred_noisy, cmap='gray')
axes[1].set_title('Blurred + Noise')
axes[1].axis('off')

axes[2].imshow(np.clip(deblurred, 0, 1), cmap='gray')
axes[2].set_title('Deblurred (Richardson–Lucy)')
axes[2].axis('off')

plt.tight_layout()
plt.show()
