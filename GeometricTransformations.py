import math
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, transform
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# === Bild über Dateidialog auswählen ===
Tk().withdraw()  # Kein leeres Fenster anzeigen
image_path = askopenfilename(
    title="Wähle ein Bild aus",
    filetypes=[("Bilder", "*.png;*.jpg;*.jpeg;*.tif;*.bmp")]
)
if not image_path:
    raise ValueError("Kein Bild ausgewählt!")

# === Bild laden ===
image = io.imread(image_path)

# In Graustufen umwandeln, falls nötig
if image.ndim == 3:
    image = color.rgb2gray(image)

# === Geometrische Transformation definieren ===
tform = transform.SimilarityTransform(
    scale=1,
    rotation=math.pi / 4,
    translation=(image.shape[0] / 2, -100)
)

# === Transformation anwenden ===
rotated = transform.warp(image, tform)
back_rotated = transform.warp(rotated, tform.inverse)

# === Darstellung ===
fig, ax = plt.subplots(nrows=3, figsize=(6, 9))

ax[0].imshow(image, cmap=plt.cm.gray)
ax[0].set_title('Original')

ax[1].imshow(rotated, cmap=plt.cm.gray)
ax[1].set_title('Transformiert (Rotation + Translation)')


for a in ax:
    a.axis('off')

plt.tight_layout()
plt.show()
