import numpy as np
from matplotlib import pyplot as plt
from skimage import io, color, img_as_float
from skimage.util import random_noise
from skimage.metrics import peak_signal_noise_ratio as psnr, mean_squared_error as mse
from skimage.restoration import (
    calibrate_denoiser,
    denoise_wavelet,
    estimate_sigma,
)
from functools import partial
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# === Bildauswahl per Dialog ===
Tk().withdraw()  # Kein leeres Tk-Fenster anzeigen
image_path = askopenfilename(
    title="Wähle ein Bild aus",
    filetypes=[("Bilder", "*.png;*.jpg;*.jpeg;*.tif;*.bmp")]
)
if not image_path:
    raise ValueError("Kein Bild ausgewählt!")

# === Bild laden ===
image = io.imread(image_path)
if image.ndim == 3:
    image = img_as_float(image)
else:
    # Graustufenbilder auf 3 Kanäle erweitern für einheitliches Handling
    image = np.dstack([image] * 3)
    image = img_as_float(image)

# === Rauschen hinzufügen ===
sigma = 0.2
noisy = random_noise(image, var=sigma**2)

# === Parameterbereiche für Kalibrierung ===
parameter_ranges = {
    'sigma': np.arange(0.1, 0.3, 0.02),
    'wavelet': ['db1', 'db2'],
    'convert2ycbcr': [True, False],
    'channel_axis': [-1],
}

# === Denoiser vorbereiten ===
_denoise_wavelet = partial(denoise_wavelet, rescale_sigma=True)

# === Default Denoising ===
default_output = denoise_wavelet(noisy, channel_axis=-1, rescale_sigma=True)

# === Kalibrierten Denoiser berechnen ===
calibrated_denoiser = calibrate_denoiser(
    noisy, _denoise_wavelet, denoise_parameters=parameter_ranges
)
calibrated_output = calibrated_denoiser(noisy)

# === Qualität messen ===
psnr_default = psnr(image, default_output)
psnr_calibrated = psnr(image, calibrated_output)

# === Darstellung ===
fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(15, 5))

for ax, img, title in zip(
    axes,
    [noisy, default_output, calibrated_output],
    [
        f"Noisy Image (σ={sigma})",
        f"Denoised (Default)\nPSNR={psnr_default:.2f}",
        f"Denoised (Calibrated)\nPSNR={psnr_calibrated:.2f}",
    ],
):
    ax.imshow(np.clip(img, 0, 1))
    ax.set_title(title)
    ax.set_yticks([])
    ax.set_xticks([])

plt.tight_layout()
plt.show()
