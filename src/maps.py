"""Чтение геоданных, расчёт площади и оформление карт."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Patch
from pyproj import Geod, Transformer


def read_raster(name):
    """Читает каналы GeoTIFF с маской пропусков и параметрами его сетки."""
    with rasterio.open(Path("data") / f"{name}.tif") as dataset:
        return dataset.read(masked=True), dataset.profile


def write_mask(name, mask, profile):
    """Сохраняет маску в сетке исходного снимка со значением пропуска 255."""
    metadata = dict(profile, count=1, dtype="uint8", nodata=255,
                    compress="deflate")
    with rasterio.open(Path("results") / name, "w", **metadata) as dataset:
        dataset.write(mask.astype("uint8"), 1)


def row_areas(profile):
    """Площадь одного пикселя по каждой широте сетки Hansen, в гектарах."""
    transform = profile["transform"]
    geod = Geod(ellps="WGS84")
    areas = []
    for row in range(profile["height"]):
        west, north = transform * (0, row)
        east, south = transform * (1, row + 1)
        area, _ = geod.polygon_area_perimeter(
            [west, east, east, west], [north, north, south, south]
        )
        areas.append(abs(area) / 10000)
    return np.array(areas)


def center(profile):
    """Возвращает широту и долготу центра окна в WGS 84."""
    xy = profile["transform"] * (profile["width"] / 2, profile["height"] / 2)
    to_wgs = Transformer.from_crs(profile["crs"], 4326, always_xy=True)
    lon, lat = to_wgs.transform(*xy)
    return round(lat, 5), round(lon, 5)


def rgb_images(images, bands):
    """Одна шкала контраста на канал для всех сопоставляемых изображений."""
    views = [np.moveaxis(img[bands].astype(float).filled(np.nan), 0, -1)
             for img in images]
    low, high = np.nanpercentile(views, [2, 98], axis=(0, 1, 2))
    return [np.nan_to_num(np.clip((v - low) / (high - low), 0, 1))
            for v in views]


def draw_maps(images, titles, overlays, legend, heading, filename):
    """Накладывает маски на снимки и сохраняет панели с общей легендой."""
    fig, axes = plt.subplots(1, len(images), figsize=(12, 4.7))
    for ax, image, title, layers in zip(axes, images, titles, overlays):
        ax.imshow(image, interpolation="nearest")
        for mask, color in layers:
            rgba = np.zeros((*mask.shape, 4))
            rgba[mask] = color
            ax.imshow(rgba, interpolation="nearest")
        ax.set(title=title, xlabel="Столбец, пиксель")
        ax.set_ylabel("Строка, пиксель")
    handles = [Patch(color=color, label=label) for label, color in legend]
    fig.legend(handles=handles, loc="lower center", ncol=len(legend),
               frameon=False)
    fig.suptitle(heading, fontsize=15)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(Path("results") / filename, dpi=145, bbox_inches="tight")
    plt.show()
    plt.close(fig)
