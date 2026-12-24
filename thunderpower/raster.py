from contextlib import contextmanager
from typing import Any, Optional, TypeAlias

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import rasterio
import shapely
from rasterio import Affine, MemoryFile, features
from rasterio.enums import Resampling
from scipy.ndimage import distance_transform_edt

Raster: TypeAlias = Any


def _fractional_raster(geom: list[shapely.Geometry], raster: Raster, oversample: int = 8) -> npt.NDArray[np.float64]:
    transform = raster.transform
    height, width = raster.height, raster.width

    high_res_transform = rasterio.Affine(transform.a / oversample, transform.b, transform.c, transform.d, transform.e / oversample, transform.f)

    high_height = height * oversample
    high_width = width * oversample

    high = features.rasterize(geom, out_shape=(high_height, high_width), fill=0, transform=high_res_transform, all_touched=True).astype(float)
    return high.reshape(height, oversample, width, oversample).sum(axis=(1, 3)) / oversample**2


def get_raster_from_geometry(geom: list[shapely.Geometry], raster: Raster, oversample: int = 1) -> npt.NDArray:
    """Rasterize geometries onto the grid of ``raster``."""
    if oversample > 1:
        return _fractional_raster(geom, raster, oversample=oversample)
    return features.rasterize(geom, fill=0, out_shape=raster.shape, transform=raster.transform)


def get_impedance_raster(
    terrain: dict[str, gpd.GeoDataFrame],
    constraints: dict[str, dict[int, int]],
    raster: Raster,
    search_polygon: Optional[shapely.Polygon] = None,
    fill_value: int = 0,
    pixel: int = 10,
    oversample: int = 1,
) -> npt.NDArray[np.float64]:
    """Rasterize terrain layers and sum their buffered penalty costs."""
    layers = [np.zeros(raster.shape)]
    covered = np.zeros(raster.shape, dtype=bool)
    for name, gdf in terrain.items():
        if search_polygon is not None:
            in_search_space = gdf['geometry'].apply(lambda g: search_polygon.distance(g) == 0)
            gdf = gdf.loc[in_search_space]
        for distance, penalty in constraints[name].items():
            try:
                if distance == 0:
                    geom = gdf['geometry'].values
                else:
                    geom = gdf['geometry'].simplify(distance / 2).buffer(distance + pixel).values
                r = get_raster_from_geometry(geom, raster, oversample=oversample)
                covered |= r > 0
                # Mask the multiply so penalty=inf outside the geometry does not become inf * 0 = nan.
                layers.append(np.multiply(penalty, r, where=r > 0, out=np.zeros_like(r, dtype=float)))
            except ValueError:
                print('invalid geometry: skip')
    # Keep float: casting inf to int silently overflows.
    impedance_raster = sum(layers)
    if fill_value > 0:
        impedance_raster[~covered] = fill_value
    return impedance_raster


def get_distance_raster(gdf: gpd.GeoDataFrame, raster: Raster) -> npt.NDArray[np.float64]:
    """Return Euclidean distance (m) from each pixel to the nearest geometry."""
    try:
        mask = get_raster_from_geometry(gdf['geometry'].values, raster) > 0
    except ValueError:
        return np.zeros(raster.shape, dtype=float)
    if not mask.any():
        return np.zeros(raster.shape, dtype=float)
    sampling = (abs(raster.transform.e), abs(raster.transform.a))
    return distance_transform_edt(~mask, sampling=sampling)


def get_delta_xy(df: pd.DataFrame, dx: int = 0, dy: int = 0) -> pd.DataFrame:
    """Return the pixel-wise difference between ``df`` and its shift by ``(dx, dy)``."""
    data_t = df.copy()
    data_t.columns = [c - dx for c in df.columns]
    data_t.index = [i - dy for i in df.index]
    return (data_t - df).reindex(index=df.index, columns=df.columns)


def get_slopes(df: pd.DataFrame) -> pd.DataFrame:
    """Return the maximum absolute 4-neighbor elevation difference per pixel."""
    a = get_delta_xy(df, 0, -1)
    b = get_delta_xy(df, 0, 1)
    c = get_delta_xy(df, -1, 0)
    d = get_delta_xy(df, 1, 0)
    return pd.concat([np.abs(dz) for dz in [a, b, c, d]]).groupby(level=0).max()


@contextmanager
def resample_raster(raster: Raster, scale: float = 1 / 3):
    """Yield an in-memory bilinearly resampled copy of ``raster``."""
    t = raster.transform

    gheight = 1
    gwidth = 1
    if t.a > -t.e:
        gheight = -t.e / t.a
    elif -t.e > t.a:
        gwidth = -t.a / t.e

    height = int(raster.height * gheight * scale)
    width = int(raster.width * gwidth * scale)
    gta = raster.width / width
    gte = raster.height / height
    transform = Affine(t.a * gta, t.b, t.c, t.d, t.e * gte, t.f)

    profile = raster.profile
    profile.update(transform=transform, driver='GTiff', height=height, width=width)

    # Rasterio arrays are ordered (band, row, col).
    data = raster.read(out_shape=(raster.count, height, width), resampling=Resampling.bilinear)

    with MemoryFile() as memfile:
        with memfile.open(**profile) as dataset:
            dataset.write(data)
            del data

        with memfile.open() as dataset:
            yield dataset
