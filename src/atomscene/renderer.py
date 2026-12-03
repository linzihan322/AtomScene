"""Off-screen image rendering with VTK."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image, ImageColor
from vtkmodules.vtkRenderingCore import vtkGlyph3DMapper

from .config import Material
from .scene import Scene

_FORMATS = {
    ".bmp": "BMP",
    ".jpeg": "JPEG",
    ".jpg": "JPEG",
    ".png": "PNG",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".webp": "WEBP",
}
_SAVE_OPTIONS = {
    "JPEG": {"quality": 95, "subsampling": 0},
    "WEBP": {"lossless": True},
}
_CELL_PATTERNS = {
    "dashed": (255, 255, 255, 255, 0, 0),
    "dotted": (255, 0, 0, 0),
    "dash-dot": (255, 255, 255, 255, 0, 0, 255, 0, 0),
}


class Renderer:
    """Off-screen renderer for evaluated scenes."""

    def render(self, scene: Scene, output: str | Path) -> Path:
        """Draw and save a scene.

        Args:
            scene: Evaluated geometry and rendering settings.
            output: Image path whose extension selects the output format.

        Returns:
            Path to the saved image.

        Raises:
            ValueError: The image extension is unsupported.
        """
        output = Path(output).expanduser()
        image_format = _FORMATS.get(output.suffix.lower())
        if image_format is None:
            raise ValueError(f"unsupported image extension: {output.suffix!r}")
        settings = scene.output
        transparent = settings.transparent and image_format in {"PNG", "TIFF", "WEBP"}
        plotter = pv.Plotter(
            off_screen=True,
            window_size=(settings.width, settings.height),
            lighting="none",
            image_scale=1,
        )
        try:
            plotter.set_background("#000000" if transparent else settings.background)
            plotter.render_window.SetMultiSamples(0)
            plotter.render_window.SetAlphaBitPlanes(1)
            if settings.antialiasing != "none":
                plotter.enable_anti_aliasing(settings.antialiasing)
            matrix = _structure_matrix(scene)
            _add_structure(plotter, scene, matrix)
            _add_cell(plotter, scene, matrix)
            _set_lighting(plotter, scene.lighting)
            _set_camera(plotter, scene.camera)
            pixels = plotter.screenshot(transparent_background=transparent)
        finally:
            plotter.close()

        image = (
            Image.fromarray(pixels, mode="RGBa").convert("RGBA")
            if transparent
            else Image.fromarray(pixels)
        )
        image.save(output, format=image_format, **_SAVE_OPTIONS.get(image_format, {}))
        return output


@dataclass(slots=True)
class _Glyph:
    point: np.ndarray
    scale: float | tuple[float, float, float]
    color: str
    material: Material
    axis: np.ndarray | None = None


def _add_glyphs(plotter, source, glyphs, matrix):
    by_material = defaultdict(list)
    for glyph in glyphs:
        by_material[glyph.material].append(glyph)
    for material, group in by_material.items():
        mesh = pv.PolyData(np.array([glyph.point for glyph in group]))
        mesh["scale"] = np.array([glyph.scale for glyph in group])
        colors = [ImageColor.getrgb(glyph.color) for glyph in group]
        translucent = material.opacity < 1
        if translucent:
            alpha = round(material.opacity * 255)
            colors = [(*rgb, alpha) for rgb in colors]
        mesh["color"] = np.array(colors, dtype=np.uint8)

        mapper = vtkGlyph3DMapper()
        mapper.SetInputData(mesh)
        mapper.SetSourceData(source)
        mapper.SetScaleArray("scale")
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SetColorModeToDirectScalars()
        mapper.SelectColorArray("color")
        if group[0].axis is None:
            mapper.OrientOff()
            mapper.SetScaleModeToScaleByMagnitude()
        else:
            mesh["axis"] = np.array([glyph.axis for glyph in group])
            mapper.SetOrientationModeToDirection()
            mapper.SetOrientationArray("axis")
            mapper.SetScaleModeToScaleByVectorComponents()

        actor = pv.Actor(mapper=mapper)
        actor.user_matrix = matrix
        prop = actor.GetProperty()
        prop.SetInterpolationToPhong()
        prop.SetAmbient(material.ambient)
        prop.SetDiffuse(material.diffuse)
        prop.SetSpecular(material.specular)
        prop.SetSpecularPower(material.shininess)
        if translucent:
            actor.ForceTranslucentOn()
            prop.BackfaceCullingOn()
        plotter.add_actor(actor, render=False)


def _structure_matrix(scene):
    settings = scene.transform
    center = settings.center
    if center is None:
        center = (
            scene.positions.mean(axis=0)
            if len(scene.positions)
            else scene.cell.sum(axis=0) / 2
        )
    x, y, z = settings.rotation
    return (
        pv.Transform()
        .translate(-np.asarray(center))
        .rotate_x(x)
        .rotate_y(y)
        .rotate_z(z)
        .translate(np.asarray(center) + settings.translation)
        .matrix
    )


def _add_structure(plotter, scene, matrix):
    atom_glyphs = [
        _Glyph(point, atom.draw_radius, atom.color, atom.material)
        for point, atom in zip(scene.positions, scene.atoms, strict=True)
        if atom.visible and atom.material.opacity > 0
    ]
    _add_glyphs(
        plotter,
        pv.Sphere(radius=1, theta_resolution=48, phi_resolution=36),
        atom_glyphs,
        matrix,
    )

    solid, left, right = [], [], []
    for bond in scene.bonds:
        if not bond.visible or bond.material.opacity == 0:
            continue
        first, second = (index - 1 for index in bond.pair)
        start, end = scene.positions[[first, second]]
        axis = end - start
        periodic = any(bond.shift)
        if periodic:
            axis = (axis + np.asarray(bond.shift) @ scene.cell) / 2
        scale = (np.linalg.norm(axis), bond.width / 2, bond.width / 2)
        first_color, second_color = (
            (scene.atoms[first].color, scene.atoms[second].color)
            if bond.color == "atoms"
            else (bond.color, bond.color)
        )
        if periodic:
            offset = axis / 2
            solid.append(
                _Glyph(start + offset, scale, first_color, bond.material, axis)
            )
            solid.append(_Glyph(end - offset, scale, second_color, bond.material, axis))
            continue
        center = (start + end) / 2
        if first_color == second_color:
            solid.append(_Glyph(center, scale, first_color, bond.material, axis))
        else:
            left.append(_Glyph(center, scale, first_color, bond.material, axis))
            right.append(_Glyph(center, scale, second_color, bond.material, axis))
    if solid or left:
        cylinder = pv.Cylinder(direction=(1, 0, 0), radius=1, height=1, resolution=32)
        _add_glyphs(plotter, cylinder, solid, matrix)
        if left:
            negative, positive = cylinder.clip(
                normal=(1, 0, 0), origin=(0, 0, 0), return_clipped=True
            )
            _add_glyphs(plotter, negative, left, matrix)
            _add_glyphs(plotter, positive, right, matrix)

    translucent = any(
        glyph.material.opacity < 1
        for group in (atom_glyphs, solid, left)
        for glyph in group
    )
    if translucent:
        plotter.enable_depth_peeling(number_of_peels=0, occlusion_ratio=0)


def _add_cell(plotter, scene, matrix):
    style = scene.cell_style
    vectors = scene.cell[np.any(scene.cell != 0, axis=1)]
    if not style.visible or style.opacity == 0 or not len(vectors):
        return
    corners = np.array(list(product((0, 1), repeat=len(vectors))))
    edges = np.triu(np.count_nonzero(corners[:, None] != corners, axis=2) == 1)
    segments = (corners @ vectors)[np.column_stack(np.nonzero(edges))]
    mesh = pv.line_segments_from_points(segments.reshape(-1, 3))
    texture = None
    if style.line_style != "solid":
        lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
        period = style.pattern_length or lengths.max() / 12
        coordinates = np.zeros((mesh.n_points, 2))
        coordinates[:, 1] = 0.5
        coordinates[1::2, 0] = lengths / period
        mesh.active_texture_coordinates = coordinates
        pattern = _CELL_PATTERNS[style.line_style]
        rgba = np.full((1, len(pattern), 4), 255, dtype=np.uint8)
        rgba[0, :, 3] = pattern
        texture = pv.Texture(rgba)
        texture.wrap = pv.Texture.WrapType.REPEAT
        texture.interpolate = False
    actor = plotter.add_mesh(
        mesh,
        color=style.color,
        line_width=style.line_width,
        opacity=style.opacity,
        texture=texture,
        lighting=False,
        reset_camera=False,
        render=False,
    )
    actor.user_matrix = matrix


def _set_lighting(plotter, settings):
    enabled = [light for light in settings.lights.values() if light.enabled]
    plotter.renderer.AutomaticLightCreationOff()
    for definition in enabled:
        light = pv.Light(
            light_type="scene light",
            position=-np.asarray(definition.direction),
            focal_point=(0, 0, 0),
            intensity=definition.intensity,
            color=definition.color,
        )
        light.SetShadowAttenuation(float(definition.shadow))
        plotter.add_light(light)
    if not enabled:
        plotter.add_light(pv.Light(light_type="scene light", intensity=0))
    if any(light.shadow for light in enabled):
        plotter.enable_shadows()
    if settings.ambient_occlusion:
        plotter.enable_ssao()


def _set_camera(plotter, settings):
    plotter.camera_position = [(0, 0, 1), (0, 0, 0), (0, 1, 0)]
    camera = plotter.camera
    camera.parallel_projection = settings.projection == "orthographic"
    plotter.reset_camera(render=False)
    if settings.target is not None:
        offset = np.asarray(settings.target) - camera.focal_point
        camera.position = np.asarray(camera.position) + offset
        camera.focal_point = settings.target
    if camera.parallel_projection and settings.parallel_scale is not None:
        camera.parallel_scale = settings.parallel_scale
    camera.Zoom(settings.zoom)
    plotter.renderer.ResetCameraClippingRange()
