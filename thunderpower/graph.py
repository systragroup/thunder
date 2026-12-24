import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely

from thunderpower.raster import Raster


def line_pixels(x1: int, y1: int) -> list[tuple[int, int]]:
    """Return all pixels touched by the line from (0, 0) to (x1, y1) (supercover)."""
    pixels = [(0, 0)]
    dx = abs(x1)
    dy = abs(y1)
    sx = 1 if x1 > 0 else (-1 if x1 < 0 else 0)
    sy = 1 if y1 > 0 else (-1 if y1 < 0 else 0)

    x, y = 0, 0
    if dx == 0:
        for _ in range(dy):
            y += sy
            pixels.append((x, y))
        return pixels
    if dy == 0:
        for _ in range(dx):
            x += sx
            pixels.append((x, y))
        return pixels

    # Integer grid traversal (scaled by 2 * dx * dy) from pixel center (0.5, 0.5).
    t_max_x = dy
    t_max_y = dx
    t_delta_x = 2 * dy
    t_delta_y = 2 * dx

    while x != x1 or y != y1:
        if t_max_x < t_max_y:
            x += sx
            t_max_x += t_delta_x
            pixels.append((x, y))
        elif t_max_y < t_max_x:
            y += sy
            t_max_y += t_delta_y
            pixels.append((x, y))
        else:
            # Line passes through a grid corner: include both adjacent cells.
            pixels.append((x + sx, y))
            pixels.append((x, y + sy))
            x += sx
            y += sy
            t_max_x += t_delta_x
            t_max_y += t_delta_y
            pixels.append((x, y))
    return pixels


def get_integrated_cost(dx: int, dy: int, imp: pd.DataFrame) -> npt.NDArray:
    """Integrate impedance along the supercover line from (0, 0) to (dx, dy)."""
    # Skip the origin pixel so shared endpoints are not double-counted.
    pixels = line_pixels(dx, dy)[1:]
    sum_pixels = sum([imp.shift(-px, axis=1).shift(-py) for px, py in pixels])
    distance = np.sqrt(dx * dx + dy * dy)
    costs = sum_pixels * (distance / len(pixels))
    return costs.values


def create_expanded_access_edges(checkpoints: shapely.LineString, raster: Raster, edges: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, tuple[int, int]]]:
    """Create source and target access edges for the line-graph expanded edges.

    Assumes expanded graph node indices are offset so indices 0 and 1 are reserved.
    """
    coords = list(checkpoints.coords)
    origin = raster.index(*coords[0])
    destination = raster.index(*coords[-1])
    node_list = [origin, destination]
    node_index = dict(zip(node_list, range(len(node_list))))
    index_node = {v: k for k, v in node_index.items()}

    source_edges = edges.loc[edges['a'].isin(node_list)][['a', 'e', 'w']].copy()
    source_edges['a'] = source_edges['a'].map(node_index)
    source_edges['w'] = source_edges['w'] / 2 + 1000
    source_edges = source_edges[['a', 'e', 'w']]
    source_edges.columns = ['a', 'b', 'w']

    target_edges = edges.loc[edges['b'].isin(node_list)][['b', 'e', 'w']].copy()
    target_edges['b'] = target_edges['b'].map(node_index)
    target_edges['w'] = target_edges['w'] / 2 + 1000
    target_edges = target_edges[['e', 'b', 'w']]
    target_edges.columns = ['a', 'b', 'w']

    access_edges = pd.concat([source_edges, target_edges])

    return access_edges, index_node


def get_path_from_predecessors(predecessors, i: int, j: int) -> list[int]:
    """Reconstruct the shortest path from node ``i`` to node ``j`` using a SciPy predecessor matrix."""
    path = [j]
    k = j
    p = 0
    while p != -9999:
        k = p = predecessors[i, k]
        path.append(p)
    return path[::-1][1:]
