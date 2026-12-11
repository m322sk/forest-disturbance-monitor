"""Проверка сегментации и подготовка участков для осмотра."""

import csv
from collections import deque
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import Window

from src.maps import write_mask
from src.prithvi import predict_burn


def save_table(path, columns, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def inspection_points(mask, profile, hectares, site, signal):
    """По каждой связной области выбирает пиксель внутри неё около центра."""
    pending = np.array(mask, dtype=bool, copy=True)
    height, width = pending.shape
    to_wgs = Transformer.from_crs(profile["crs"], 4326, always_xy=True)
    areas = np.broadcast_to(np.asarray(hectares).reshape(-1, 1), mask.shape)
    records = []
    # Соседние по стороне или углу пиксели образуют один участок.
    for row, col in zip(*np.where(pending)):
        if not pending[row, col]:
            continue
        queue = deque([(row, col)])
        pending[row, col] = False
        pixels = []
        while queue:
            y, x = queue.popleft()
            pixels.append((y, x))
            for yy in range(max(0, y - 1), min(height, y + 2)):
                for xx in range(max(0, x - 1), min(width, x + 2)):
                    if pending[yy, xx]:
                        pending[yy, xx] = False
                        queue.append((yy, xx))
        points = np.asarray(pixels)
        distances = ((points - points.mean(axis=0)) ** 2).sum(axis=1)
        y, x = points[distances.argmin()]
        xy = profile["transform"] * (x + 0.5, y + 0.5)
        lon, lat = to_wgs.transform(*xy)
        area = areas[points[:, 0], points[:, 1]].sum()
        records.append([site, signal, round(lat, 6), round(lon, 6),
                        len(points), round(float(area), 4)])
    return sorted(records, key=lambda row: -row[-1])


POINT_COLUMNS = ["Участок", "Сигнал", "Широта", "Долгота", "Пиксели",
                 "Площадь, га"]


def monitor_image(path, model):
    """Обрабатывает центральное окно стороной 224 пикселя из HLS GeoTIFF."""
    path = Path(path)
    with rasterio.open(path) as src:
        if src.count != 6 or min(src.width, src.height) < 224:
            raise ValueError("Нужны шесть каналов HLS и окно не менее 224 × 224.")
        if not src.crs or not src.crs.is_projected:
            raise ValueError("Для расчёта площади нужна проекция в метрах.")
        if not np.isclose(src.crs.linear_units_factor[1], 1):
            raise ValueError("Единицы проекции должны быть метрами.")
        win = Window((src.width - 224) // 2, (src.height - 224) // 2, 224, 224)
        bands = src.read(window=win, masked=True)
        profile = dict(driver="GTiff", crs=src.crs, width=224, height=224,
                       transform=src.window_transform(win))
    valid = (~np.ma.getmaskarray(bands) & np.isfinite(bands.data)
             & (bands.data != -9999)).all(axis=0)
    if not valid.any():
        raise ValueError("В выбранном окне нет пикселей с шестью наблюдениями.")
    prediction = predict_burn(bands.data, valid, model=model)
    pixel_ha = abs(profile["transform"].determinant) / 10000
    prefix = "custom_" + path.stem
    write_mask(prefix + ".tif", prediction, profile)
    rows = inspection_points(prediction == 1, profile, pixel_ha,
                             path.stem, "Гарь")
    save_table(Path("results") / (prefix + ".csv"), POINT_COLUMNS, rows)
    return prefix, float((prediction == 1).sum() * pixel_ha)


def evaluate_windows(path, model):
    """Считает IoU отдельно на каждом окне с известной маской MTBS."""
    scores = []
    with np.load(path, allow_pickle=False) as windows:
        for scene in windows["scenes"]:
            bands = windows[f"{scene}_image"]
            labels = windows[f"{scene}_label"]
            valid = np.isfinite(bands).all(axis=0)
            pred = predict_burn(bands, valid, model=model)
            scored = valid & np.isin(labels, [0, 1])
            truth, burn = labels == 1, pred == 1
            hit = int(np.sum(scored & truth & burn))
            extra = int(np.sum(scored & ~truth & burn))
            missed = int(np.sum(scored & truth & ~burn))
            union = hit + extra + missed
            iou = round(hit / union, 6) if union else None
            scores.append([str(scene), int(scored.sum()), hit, extra,
                           missed, iou])
    return scores
