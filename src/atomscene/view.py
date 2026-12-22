"""Compute framing for the drawable geometry in a scene."""

import numpy as np
import pyvista as pv
from pydantic import TypeAdapter

from .config import Selector
from .scene import _bond_segments, _cell_segments, _selection

_MARGIN = 1.08
_SELECTOR = TypeAdapter(Selector)


def _structure_transform(scene, translation):
    x, y, z = scene.transform.rotation
    return (
        pv.Transform()
        .translate(-scene.center)
        .rotate_x(x)
        .rotate_y(y)
        .rotate_z(z)
        .translate(*translation, 0)
    )


def _camera_frame(scene, points, radii, axes):
    points = points - scene.center
    squared = np.sum(points**2, axis=1)
    radial = np.sqrt(np.maximum(squared - np.sum(points * axes, axis=1) ** 2, 0))
    radius = (
        float(np.sqrt(squared + radii**2 + 2 * radii * radial).max(initial=0)) or 1.0
    )
    aspect = scene.output.width / scene.output.height
    # The tangent cone of a sphere at distance 4R has half-slope 1/sqrt(15).
    extent = 1 / np.sqrt(15) if scene.camera.projection == "perspective" else radius
    return 4 * radius, aspect, extent * _MARGIN / min(1, aspect)


def _framing_geometry(scene, selector=None):
    selected = (
        None
        if selector is None
        else _selection(
            _SELECTOR.validate_python(selector),
            np.array([a.element for a in scene.atoms]),
        )
    )
    points, radii, axes = [], [], []
    for index, (point, atom) in enumerate(
        zip(scene.positions, scene.atoms, strict=True)
    ):
        if (
            atom.visible
            and atom.material.opacity > 0
            and (selected is None or selected[index])
        ):
            points.append(point)
            radii.append(atom.draw_radius)
            axes.append((0, 0, 0))
    for bond in scene.bonds:
        if not bond.visible or bond.material.opacity == 0:
            continue
        if selected is not None and not all(selected[index - 1] for index in bond.pair):
            continue
        for start, end in _bond_segments(scene, bond):
            axis = end - start
            axis /= np.linalg.norm(axis)
            points.extend((start, end))
            radii.extend((bond.width / 2,) * 2)
            axes.extend((axis, axis))
    if selected is None:
        corners = _cell_segments(scene).reshape(-1, 3)
        points.extend(corners)
        radii.extend([0] * len(corners))
        axes.extend([(0, 0, 0)] * len(corners))
    return (
        np.array(points).reshape(-1, 3),
        np.array(radii),
        np.array(axes).reshape(-1, 3),
    )


def _fit_view(scene, selector):
    points, radii, axes = _framing_geometry(scene)
    distance, aspect, initial_extent = _camera_frame(scene, points, radii, axes)
    if selector is not None:
        points, radii, axes = _framing_geometry(scene, selector)
    if not len(points):
        raise ValueError("no visible geometry to fit")
    transform = _structure_transform(scene, (0, 0))
    points = transform.apply(points)
    axes = axes @ transform.matrix[:3, :3].T
    aspect_xy = np.array([aspect, 1.0])
    perspective = scene.camera.projection == "perspective"

    def pan_limits(extent):
        half_sizes = aspect_xy * extent
        sx, sy = half_sizes if perspective else (0.0, 0.0)
        normals = np.array([[1, 0, sx], [0, 1, sy], [-1, 0, sx], [0, -1, sy]])
        # Each sphere uses the whole plane normal. A cylinder cap uses its
        # component perpendicular to the cylinder axis.
        projected = np.sqrt(
            np.maximum(np.sum(normals**2, axis=1) - (axes @ normals.T) ** 2, 0)
        )
        support = (points @ normals.T + radii[:, None] * projected).max(axis=0)
        boundary = half_sizes * (distance if perspective else 1)
        return support[2:] - boundary, boundary - support[:2]

    lower, upper = pan_limits(0)
    if np.all(lower <= upper):
        return tuple((lower + upper) / 2), 1.0
    if perspective:
        # Center each projected axis at its own tightest extent.
        small, large = np.zeros(2), np.full(2, initial_extent)
        for _ in range(40):
            middle = (small + large) / 2
            lower, upper = pan_limits(middle)
            fits = lower <= upper
            small = np.where(fits, small, middle)
            large = np.where(fits, middle, large)
        lower, upper = pan_limits(large)
        extent = max(large)
    else:
        extent = max((lower - upper) / (2 * aspect_xy))
    return tuple((lower + upper) / 2), initial_extent / (extent * _MARGIN)
