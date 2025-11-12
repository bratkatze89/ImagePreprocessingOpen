import matplotlib.pyplot as plt
import numpy as np
from skimage import io, color, exposure, img_as_float
from tkinter import Tk
from tkinter.filedialog import askopenfilename

def plot_img_and_hist(image, axes, bins=256):
    """Plot an image along with its histogram and cumulative histogram."""
    image = img_as_float(image)
    ax_img, ax_hist = axes
    ax_cdf = ax_hist.twinx()

    # Display image
    ax_img.imshow(image, cmap=plt.cm.gray)
    ax_img.set_axis_off()

    # Display histogram
    ax_hist.hist(image.ravel(), bins=bins, histtype='step', color='black')
    ax_hist.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))
    ax_hist.set_xlabel('Pixel intensity')
    ax_hist.set_xlim(0, 1)
    ax_hist.set_yticks([])

    # Display cumulative distribution
    img_cdf, bins = exposure.cumulative_distribution(image, bins)
    ax_cdf.plot(bins, img_cdf, 'r')
    ax_cdf.set_yticks([])

    return ax_img, ax_hist, ax_cdf


# === Bild über Dateidialog laden ===
Tk().withdraw()
image_path = askopenfilename(
    title="Wähle ein Bild aus",
    filetypes=[("Bilder", "*.png;*.jpg;*.jpeg;*.tif;*.bmp")]
)
if not image_path:
    raise ValueError("Kein Bild ausgewählt!")

# === Bild laden und Graustufen erstellen ===
img = io.imread(image_path)
if img.ndim == 3:
    img = color.rgb2gray(img)
img = img_as_float(img)

# === Adaptive Histogram Equalization (CLAHE) anwenden ===
img_adapteq = exposure.equalize_adapthist(img, clip_limit=0.03)

# === Ergebnisse anzeigen ===
fig = plt.figure(figsize=(8, 4))
axes = np.zeros((2, 2), dtype=object)
axes[0, 0] = fig.add_subplot(2, 2, 1)
axes[0, 1] = fig.add_subplot(2, 2, 2, sharex=axes[0, 0], sharey=axes[0, 0])
axes[1, 0] = fig.add_subplot(2, 2, 3)
axes[1, 1] = fig.add_subplot(2, 2, 4, sharex=axes[1, 0], sharey=axes[1, 0])

# Originalbild
ax_img, ax_hist, ax_cdf = plot_img_and_hist(img, axes[:, 0])
ax_img.set_title('Original image')

y_min, y_max = ax_hist.get_ylim()
ax_hist.set_ylabel('Number of pixels')
ax_hist.set_yticks(np.linspace(0, y_max, 5))

# CLAHE Bild
ax_img, ax_hist, ax_cdf = plot_img_and_hist(img_adapteq, axes[:, 1])
ax_img.set_title('CLAHE (Adaptive Equalization)')
ax_cdf.set_ylabel('Fraction of total intensity')
ax_cdf.set_yticks(np.linspace(0, 1, 5))

fig.tight_layout()
plt.show()
