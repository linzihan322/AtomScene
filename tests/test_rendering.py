import numpy as np
import pytest
from ase import Atoms
from PIL import Image, JpegImagePlugin
from typer.testing import CliRunner

from atomscene import (
    Evaluator,
    RenderConfig,
    StructureReadError,
    read_structure,
    render,
)
from atomscene.cli import app


def settings(**changes):
    config = RenderConfig(
        output={
            "width": 180,
            "height": 120,
            "transparent": True,
            "antialiasing": "none",
        },
        **changes,
    )
    config.use("default")
    return config


def pixels(atoms, config, tmp_path):
    image = render(atoms, config=config, output=tmp_path / "scene.png")
    with Image.open(image) as loaded:
        return np.array(loaded)


def test_translucent_atom_uses_straight_alpha_and_overlapping_atoms_blend(tmp_path):
    config = settings(
        atoms=[
            {
                "selector": "O",
                "color": "#c04020",
                "material": {"ambient": 1, "diffuse": 0, "specular": 0, "opacity": 0.5},
            }
        ],
        bonding=[{"between": ["all", "all"], "calculate": False}],
    )
    config.output.antialiasing = "fxaa"
    single = pixels(Atoms("O"), config, tmp_path)
    overlap = pixels(Atoms("O2", positions=[[0, 0, -1], [0, 0, 1]]), config, tmp_path)
    assert single[0, 0, 3] == 0
    assert single[60, 90, :3] == pytest.approx([192, 64, 32], abs=2)
    assert single[60, 90, 3] == pytest.approx(128, abs=2)
    assert overlap[60, 90, 3] == pytest.approx(192, abs=2)


def test_split_bond_uses_endpoint_colors_with_uniform_opacity(tmp_path):
    config = settings(
        atoms=[
            {"selector": "all", "visible": False},
            {"selector": "O", "color": "#ff0000"},
            {"selector": "H", "color": "#0000ff"},
        ],
        bonds=[
            {
                "between": ["all", "all"],
                "width": 0.26,
                "material": {"ambient": 1, "diffuse": 0, "specular": 0, "opacity": 0.7},
            }
        ],
    )
    image = pixels(
        Atoms("OH", positions=[[-0.45, 0, 0], [0.45, 0, 0]]), config, tmp_path
    )
    row = image[image.shape[0] // 2]
    bond = row[row[:, 3] > 0]
    red = np.count_nonzero(bond[:, 0])
    blue = np.count_nonzero(bond[:, 2])
    assert red == pytest.approx(blue, abs=1)
    assert bond[0, 0] and bond[-1, 2]
    np.testing.assert_allclose(bond[:, 3], 0.7 * 255, atol=2)


@pytest.mark.parametrize("periodic", [False, True])
def test_bond_colors_split_the_gap_between_drawn_spheres(tmp_path, periodic):
    atoms = Atoms(
        "OH",
        positions=[[1, 2, 2], [5 if periodic else 3, 2, 2]],
        cell=[6, 4, 4],
        pbc=[periodic, False, False],
    )
    config = settings(
        atoms=[
            {
                "selector": "all",
                "display_radius": "covalent",
                "covalent_radius": 1,
                "material": {"ambient": 0, "diffuse": 0, "specular": 0},
            },
            {"selector": "O", "scale": 1.1, "color": "#ff0000"},
            {"selector": "H", "scale": 0.2, "color": "#0000ff"},
        ],
        bonding=[{"between": ["all", "all"], "cutoff": 2.1}],
        bonds=[
            {
                "between": ["all", "all"],
                "width": 0.16,
                "material": {"ambient": 1, "diffuse": 0, "specular": 0},
            }
        ],
        cell={"visible": False},
    )
    row = pixels(atoms, config, tmp_path)[60]
    red = np.count_nonzero(row[:, 0])
    blue = np.count_nonzero(row[:, 2])
    assert red > 3
    assert red == pytest.approx(blue, abs=2)


def test_periodic_bonds_draw_only_the_two_half_bonds(tmp_path):
    atoms = Atoms(
        "OH",
        positions=[[0.3, 0, 0], [1.7, 0, 0]],
        cell=[2, 3, 3],
        pbc=[True, False, False],
    )
    config = settings(
        atoms=[
            {"selector": "all", "visible": False},
            {"selector": "O", "color": "#ff0000"},
            {"selector": "H", "color": "#0000ff"},
        ],
        bonds=[
            {
                "between": ["all", "all"],
                "material": {"ambient": 1, "diffuse": 0, "specular": 0},
            }
        ],
    )
    image = pixels(atoms, config, tmp_path)
    red = np.flatnonzero((image[..., 0] == 255).any(axis=0))
    blue = np.flatnonzero((image[..., 2] == 255).any(axis=0))
    assert red[-1] < blue[0]
    assert not image[:, red[-1] + 1 : blue[0], 3].any()
    # Each half is 0.3 Å of the 2 Å span from the outer ends of both cylinders.
    expected_length = 0.15 * (blue[-1] - red[0] + 1)
    assert len(red) == pytest.approx(expected_length, abs=1)
    assert len(blue) == pytest.approx(expected_length, abs=1)


@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
def test_projection_and_zoom(projection, tmp_path):
    atoms = Atoms("C2", positions=[[-1.4, 0, -1.5], [1.4, 0, 1.5]])
    config = settings(
        camera={"projection": projection},
        atoms=[{"selector": "C", "covalent_radius": 0.65, "scale": 1}],
        bonding=[{"between": ["all", "all"], "calculate": False}],
    )
    config.output.width, config.output.height = 400, 240

    def diameters(zoom):
        config.camera.zoom = zoom
        mask = pixels(atoms, config, tmp_path)[..., 3] > 0
        return np.array([half.any(axis=1).sum() for half in np.hsplit(mask, 2)])

    far, near = diameters(1)
    if projection == "orthographic":
        assert far == near
    else:
        assert far < near
    assert diameters(0.75) == pytest.approx(np.array([far, near]) * 0.75, abs=2)


@pytest.mark.parametrize(
    ("projection", "size"), [("orthographic", (170, 110)), ("perspective", (110, 170))]
)
def test_reset_preserves_scale_across_rotations(projection, size, tmp_path):
    atoms = Atoms("CO", positions=[[12, -5, 8], [18, -5, 8]])
    config = settings(
        camera={"projection": projection, "zoom": 2}, transform={"translation": [2, -1]}
    )
    config.output.width, config.output.height = size
    scene = Evaluator().evaluate(atoms, config)
    scene.reset_view(config=config)
    assert config.transform.translation == (0, 0)
    assert config.camera.zoom == 1
    spans = []
    for angle in (0, 90):
        config.transform.rotation = (0, 0, angle)
        image = pixels(atoms, config, tmp_path)
        rows, columns = np.nonzero(image[..., 3])
        assert 0 < columns.min() < columns.max() < size[0] - 1
        assert 0 < rows.min() < rows.max() < size[1] - 1
        spans.append((np.ptp(columns), np.ptp(rows)))
    assert spans[0][0] > spans[0][1]
    assert spans[1] == pytest.approx(spans[0][::-1], abs=2)


def assert_fitted(mask):
    height, width = mask.shape
    rows, columns = np.nonzero(mask)
    assert 0 < columns.min() < columns.max() < width - 1
    assert 0 < rows.min() < rows.max() < height - 1
    assert max(np.ptp(columns) / width, np.ptp(rows) / height) > 0.8
    assert (rows.min() + rows.max()) / 2 == pytest.approx((height - 1) / 2, abs=2)
    assert (columns.min() + columns.max()) / 2 == pytest.approx((width - 1) / 2, abs=2)


@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
def test_fit_frames_the_cell_or_a_selection(projection, tmp_path):
    atoms = Atoms("ON", positions=[[0.4, 0.4, -0.5], [2.6, 0.6, 0.9]], cell=[4, 2, 0])
    config = settings(
        camera={"projection": projection},
        transform={"rotation": [15, -10, 10]},
        cell={"visible": True, "color": "#00ff00"},
        atoms=[
            {
                "selector": "all",
                "material": {"ambient": 1, "diffuse": 0, "specular": 0},
            },
            {"selector": "O", "color": "#ff0000"},
            {"selector": "N", "color": "#0000ff"},
        ],
    )
    scene = Evaluator().evaluate(atoms, config)
    scene.fit_view(config=config)
    whole = pixels(atoms, config, tmp_path)
    assert (whole[..., 1] == 255).any()
    assert_fitted(whole[..., 3] > 0)

    scene.fit_view("N", config=config)
    selected = pixels(atoms, config, tmp_path)
    assert_fitted(selected[..., 2] == 255)


def test_perspective_fit_centers_geometry_at_different_depths(tmp_path):
    atoms = Atoms("C2", positions=[[-4, -0.8, -5], [4, 0.8, 5]])
    config = settings(camera={"projection": "perspective"})
    config.output.width, config.output.height = 400, 240
    Evaluator().evaluate(atoms, config).fit_view(config=config)
    saved = RenderConfig.load(config.save(tmp_path / "fit.toml"))
    assert_fitted(pixels(atoms, saved, tmp_path)[..., 3] > 0)


@pytest.mark.parametrize("primitive", ["sphere", "bond"])
def test_phong_specular_and_shininess_change_highlights(primitive, tmp_path):
    config = settings(
        materials={
            "probe": {
                "ambient": 0,
                "diffuse": 0,
                "specular": 0,
                "shininess": 12,
                "opacity": 1,
            }
        },
        atoms=[
            {
                "selector": "all",
                "color": "#000000",
                "material": "probe",
                "visible": primitive == "sphere",
            }
        ],
        bonds=[
            {
                "between": ["all", "all"],
                "width": 0.3,
                "color": "#000000",
                "material": "probe",
            }
        ],
        lighting={
            "lights": {
                "key": {"direction": [0, 0, -1], "intensity": 1, "color": "#ffffff"},
                "fill": {"enabled": False},
            }
        },
    )
    atoms = (
        Atoms("O")
        if primitive == "sphere"
        else Atoms("OH", positions=[[-0.45, 0, 0], [0.45, 0, 0]])
    )
    dark = pixels(atoms, config, tmp_path)[..., 0]
    config.materials["probe"].specular = 0.65
    broad = pixels(atoms, config, tmp_path)[..., 0]
    config.materials["probe"].shininess = 80
    narrow = pixels(atoms, config, tmp_path)[..., 0]
    assert broad.max() > dark.max()
    assert 0 < (narrow > narrow.max() / 2).sum() < (broad > broad.max() / 2).sum()


@pytest.mark.parametrize(
    ("suffix", "image_format", "mode"),
    [
        (".PNG", "PNG", "RGBA"),
        (".tiff", "TIFF", "RGBA"),
        (".webp", "WEBP", "RGBA"),
        (".jpeg", "JPEG", "RGB"),
        (".bmp", "BMP", "RGB"),
    ],
)
def test_output_format_from_extension(tmp_path, suffix, image_format, mode):
    output = render(Atoms("O"), config=settings(), output=tmp_path / f"atom{suffix}")
    with Image.open(output) as image:
        assert (image.format, image.mode, image.size) == (
            image_format,
            mode,
            (180, 120),
        )
        if image_format == "JPEG":
            assert JpegImagePlugin.get_sampling(image) == 0


def test_cli_writes_default_png_and_reports_invalid_extension(tmp_path):
    structure = tmp_path / "water@surface.xyz"
    structure.write_text("3\nwater\nO 0 0 0\nH 0.76 0.58 0\nH -0.76 0.58 0\n")
    config = settings().save(tmp_path / "view.toml")
    runner = CliRunner()
    result = runner.invoke(app, ["render", str(structure), "-c", str(config)])
    assert result.exit_code == 0, result.output
    with Image.open(structure.with_suffix(".png")) as image:
        assert image.size == (180, 120)

    invalid = tmp_path / "water.invalid"
    result = runner.invoke(app, ["render", str(structure), "-o", str(invalid)])
    assert result.exit_code == 1
    assert result.stderr
    assert not invalid.exists()


def test_cli_reports_invalid_configuration(tmp_path):
    structure = tmp_path / "atom.xyz"
    structure.write_text("1\n\nO 0 0 0\n")
    config = tmp_path / "view.toml"
    config.write_text("[camera]\nzoom = 0\n")
    result = CliRunner().invoke(app, ["render", str(structure), "-c", str(config)])
    assert result.exit_code == 1
    assert result.stderr
    assert not structure.with_suffix(".png").exists()


@pytest.mark.parametrize(
    ("name", "contents"),
    [
        ("unknown.bad", "unknown data\n"),
        ("empty.xyz", "\n"),
        ("broken.vasp", "incomplete\n"),
        ("unknown-element.xyz", "1\nInvalid element\nQq 0 0 0\n"),
        ("POSCAR", "Invalid element\n1\n1 0 0\n0 1 0\n0 0 1\nQq\n1\nDirect\n0 0 0\n"),
    ],
)
def test_structure_read_error_preserves_source_and_cause(tmp_path, name, contents):
    structure = tmp_path / name
    structure.write_text(contents)
    with pytest.raises(StructureReadError) as error:
        read_structure(structure)
    assert error.value.source == structure
    assert error.value.__cause__ is not None


def test_read_structure_uses_last_frame(tmp_path):
    structure = tmp_path / "CO@Ni.xyz"
    structure.write_text("1\nfirst\nNi 0 0 0\n2\nlast\nC 0 0 0\nO 1.15 0 0\n")
    assert read_structure(str(structure)).get_chemical_symbols() == ["C", "O"]


def test_cli_reports_unreadable_structure(tmp_path):
    structure = tmp_path / "invalid.xyz"
    structure.write_text("1\nInvalid element\nQq 0 0 0\n")
    result = CliRunner().invoke(app, ["render", str(structure)], catch_exceptions=False)
    assert result.exit_code == 1
    assert result.stderr
    assert not structure.with_suffix(".png").exists()


def test_structure_rotation_moves_atoms_bonds_and_cell_together(tmp_path):
    atoms = Atoms(
        "OH",
        positions=[[0.15, 0.16, 0], [1.05, 0.16, 0]],
        cell=[1.5, 0.45, 0],
    )
    config = settings(
        cell={"visible": True, "color": "#00ff00", "line_width": 2},
        materials={
            "flat": {"base": "standard", "ambient": 1, "diffuse": 0, "specular": 0}
        },
        atoms=[
            {"selector": "all", "scale": 0.2, "color": "#ff0000", "material": "flat"}
        ],
        bonds=[{"between": ["all", "all"], "color": "#0000ff", "material": "flat"}],
    )
    horizontal = pixels(atoms, config, tmp_path)
    config.transform.rotation = (0, 0, 90)
    vertical = pixels(atoms, config, tmp_path)
    for channel in range(3):
        assert horizontal[..., channel].any() and vertical[..., channel].any()
        rows, columns = np.nonzero(horizontal[..., channel])
        assert np.ptp(columns) > np.ptp(rows)
        rows, columns = np.nonzero(vertical[..., channel])
        assert np.ptp(rows) > np.ptp(columns)


def test_fixed_axis_rotation_projects_y_and_z_onto_the_view(tmp_path):
    atoms = Atoms("CON", positions=[[0, 0, 0], [0, 3, 0], [0, 0, 2]])
    config = settings(
        transform={"rotation": [90, 90, 0]},
        atoms=[
            {
                "selector": "all",
                "material": {"ambient": 1, "diffuse": 0, "specular": 0},
            },
            {"selector": "C", "color": "#ff0000"},
            {"selector": "O", "color": "#00ff00"},
            {"selector": "N", "color": "#0000ff"},
        ],
    )
    image = pixels(atoms, config, tmp_path)
    carbon, oxygen, nitrogen = [
        np.argwhere(image[..., channel]).mean(axis=0) for channel in range(3)
    ]
    assert oxygen[0] == pytest.approx(carbon[0], abs=1)
    assert oxygen[1] > carbon[1]
    assert nitrogen[0] > carbon[0]
    assert nitrogen[1] == pytest.approx(carbon[1], abs=1)


def test_disabled_lights_leave_only_ambient_color(tmp_path):
    config = settings(
        atoms=[
            {
                "selector": "O",
                "color": "#ffffff",
                "material": {"ambient": 0.2, "diffuse": 0.8, "specular": 0},
            }
        ],
        lighting={"lights": {"key": {"enabled": False}, "fill": {"enabled": False}}},
    )
    image = pixels(Atoms("O"), config, tmp_path)
    assert image[60, 90, :3] == pytest.approx([51, 51, 51], abs=1)


def test_shadow_attenuates_only_the_selected_light(tmp_path):
    atoms = Atoms("CO", positions=[(0, 0, 0), (-0.9, 0, 1)])
    config = settings(
        atoms=[
            {
                "selector": "all",
                "display_radius": "vdw",
                "scale": 1,
                "color": "#ffffff",
                "material": {"ambient": 0, "diffuse": 1, "specular": 0, "opacity": 1},
            },
            {"selector": "C", "vdw_radius": 0.8},
            {"selector": "O", "vdw_radius": 0.45},
        ],
        bonding=[{"between": ["all", "all"], "calculate": False}],
        lighting={
            "lights": {
                "key": {"direction": [1, 0, -1], "intensity": 2, "color": "#ff0000"},
                "fill": {"direction": [1, 0, -1], "intensity": 2, "color": "#00ff00"},
            }
        },
    )
    full = pixels(atoms, config, tmp_path)
    config.lighting.lights["key"].shadow = True
    shadowed = pixels(atoms, config, tmp_path)
    lit = full[..., 0] > full[..., 0].max() / 2
    assert (shadowed[..., 0][lit] < full[..., 0][lit] / 2).any()
    np.testing.assert_allclose(shadowed[..., 1][lit], full[..., 1][lit], atol=1)


def test_cell_edges_follow_oblique_lattice_vectors(tmp_path):
    atoms = Atoms("Si", cell=[[1.6, 0, 0], [-0.55, 0.8, 0], [0, 0, 0]])
    config = settings(
        cell={"visible": True, "line_width": 2},
        atoms=[{"selector": "all", "visible": False}],
    )
    drawn = pixels(atoms, config, tmp_path)[..., 3] > 0
    top, bottom = np.flatnonzero(drawn.any(axis=1))[[0, -1]]
    offset = (bottom - top) // 4
    upper_left = np.flatnonzero(drawn[top + offset])[0]
    lower_left = np.flatnonzero(drawn[bottom - offset])[0]
    assert upper_left < lower_left


def test_cell_line_style_controls_strokes_color_width_and_alpha(tmp_path):
    atoms = Atoms("Si", cell=[3.6, 0, 0])
    config = settings(
        atoms=[{"selector": "all", "visible": False}],
        cell={
            "visible": True,
            "color": "#3366cc",
            "line_width": 3,
            "opacity": 0.5,
            "pattern_length": 0.6,
        },
    )
    solid = pixels(atoms, config, tmp_path)
    solid_mask = solid[..., 3] > 0
    assert solid[solid_mask][0] == pytest.approx([51, 102, 204, 128], abs=2)
    config.cell.line_width = 1
    thin_mask = pixels(atoms, config, tmp_path)[..., 3] > 0
    assert solid_mask.sum(axis=0).max() > thin_mask.sum(axis=0).max()

    def strokes(style):
        config.cell.line_style = style
        drawn = pixels(atoms, config, tmp_path)[..., 3].any(axis=0)
        edges = np.diff(drawn.astype(int), prepend=0, append=0)
        return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)

    dashes = strokes("dashed")
    dots = strokes("dotted")
    mixed = strokes("dash-dot")
    assert len(dashes) == len(dots) == 6
    assert dashes.min() > dots.max()
    assert len(mixed) == 12
    changes = np.diff(mixed)
    assert np.all(changes[:-1] * changes[1:] < 0)
    config.cell.pattern_length = 1.2
    assert len(strokes("dashed")) == 3
