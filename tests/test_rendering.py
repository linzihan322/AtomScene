import numpy as np
import pytest
from ase import Atoms
from PIL import Image, JpegImagePlugin
from typer.testing import CliRunner

from atomscene import Evaluator, RenderConfig, render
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
                "material": {"ambient": 1, "diffuse": 0, "specular": 0, "opacity": 0.5},
            }
        ],
    )
    image = pixels(
        Atoms("OH", positions=[[-0.45, 0, 0], [0.45, 0, 0]]), config, tmp_path
    )
    assert image[60, 72] == pytest.approx([255, 0, 0, 128], abs=2)
    assert image[60, 108] == pytest.approx([0, 0, 255, 128], abs=2)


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
    assert red[-1] < 90 < blue[0]
    assert not image[:, 90, 3].any()
    # Each half is 0.3 Å of the 2 Å span from the outer ends of both cylinders.
    expected_length = 0.15 * (blue[-1] - red[0] + 1)
    assert len(red) == pytest.approx(expected_length, abs=1)
    assert len(blue) == pytest.approx(expected_length, abs=1)


@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
def test_camera_zoom_enlarges_render(projection, tmp_path):
    config = settings(camera={"projection": projection})
    atom = Atoms("O")
    smaller = pixels(atom, config, tmp_path)
    config.camera.zoom = 1.25
    larger = pixels(atom, config, tmp_path)
    assert np.count_nonzero(larger[..., 3]) > np.count_nonzero(smaller[..., 3]) * 1.3


@pytest.mark.parametrize(
    ("projection", "size"), [("orthographic", (170, 110)), ("perspective", (110, 170))]
)
def test_reset_frames_every_rotation(projection, size, tmp_path):
    atoms = Atoms("CO", positions=[[12, -5, 8], [18, -5, 8]])
    config = settings(
        camera={"projection": projection, "zoom": 2}, transform={"translation": [2, -1]}
    )
    config.output.width, config.output.height = size
    scene = Evaluator().evaluate(atoms, config)
    scene.reset_view(config=config)
    assert config.transform.translation == (0, 0)
    assert config.camera.zoom == 1
    for rotation in [(0, 0, 0), (0, 0, 90), (20, 70, 30)]:
        config.transform.rotation = rotation
        image = pixels(atoms, config, tmp_path)
        rows, columns = np.nonzero(image[..., 3])
        assert 0 < columns.min() < columns.max() < size[0] - 1
        assert 0 < rows.min() < rows.max() < size[1] - 1


@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
def test_fit_can_frame_the_cell_or_a_selection_and_survives_save(projection, tmp_path):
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
    whole_zoom = config.camera.zoom
    whole = pixels(atoms, config, tmp_path)
    height, width = whole.shape[:2]
    rows, columns = np.nonzero(whole[..., 3])
    assert 0 < columns.min() < columns.max() < width - 1
    assert 0 < rows.min() < rows.max() < height - 1
    assert (whole[..., 1] == 255).any()

    scene.fit_view("N", config=config)
    assert config.camera.zoom > whole_zoom
    selected = pixels(atoms, config, tmp_path)
    rows, columns = np.nonzero(selected[..., 2] == 255)
    assert (rows.min() + rows.max()) / 2 == pytest.approx((height - 1) / 2, abs=2)
    assert (columns.min() + columns.max()) / 2 == pytest.approx((width - 1) / 2, abs=2)
    if projection == "perspective":
        saved = RenderConfig.load(config.save(tmp_path / "fit.toml"))
        np.testing.assert_array_equal(pixels(atoms, saved, tmp_path), selected)


def test_perspective_fit_centers_geometry_at_different_depths(tmp_path):
    atoms = Atoms("C2", positions=[[-4, -0.8, -5], [4, 0.8, 5]])
    config = settings(camera={"projection": "perspective"})
    config.output.width, config.output.height = 400, 240
    Evaluator().evaluate(atoms, config).fit_view(config=config)
    rows, columns = np.nonzero(pixels(atoms, config, tmp_path)[..., 3])
    assert (columns.min() + columns.max()) / 2 == pytest.approx(199.5, abs=1)
    assert (rows.min() + rows.max()) / 2 == pytest.approx(119.5, abs=1)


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
            "lights": {"key": {"direction": [0, 0, -1]}, "fill": {"enabled": False}}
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
    assert broad.max() > dark.max() + 70
    assert 0 < np.count_nonzero(narrow > 50) < np.count_nonzero(broad > 50)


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
    structure = tmp_path / "water.xyz"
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
    assert str(structure) in result.stderr
    assert str(invalid) in result.stderr
    assert "unsupported image extension" in result.stderr
    assert not invalid.exists()


def test_cli_reports_invalid_configuration_before_reading_structure(tmp_path):
    structure = tmp_path / "empty.xyz"
    structure.touch()
    config = tmp_path / "view.toml"
    config.write_text("[camera]\nzoom = 0\n")
    result = CliRunner().invoke(app, ["render", str(structure), "-c", str(config)])
    assert result.exit_code == 1
    assert "load configuration" in result.stderr
    assert str(config) in result.stderr
    assert "camera.zoom" in result.stderr
    assert not structure.with_suffix(".png").exists()


@pytest.mark.parametrize(
    ("name", "contents", "reason"),
    [
        ("unknown.bad", "unknown data\n", "unrecognized file format"),
        ("empty.xyz", "\n", "no valid frames"),
        ("broken.vasp", "incomplete\n", "scaling"),
    ],
)
def test_cli_reports_unreadable_structure(tmp_path, name, contents, reason):
    structure = tmp_path / name
    structure.write_text(contents)
    result = CliRunner().invoke(app, ["render", str(structure)])
    assert result.exit_code == 1
    assert "read structure" in result.stderr
    assert str(structure) in result.stderr
    assert reason in result.stderr
    assert not structure.with_suffix(".png").exists()


def test_structure_rotation_moves_atoms_bonds_and_cell_together(tmp_path):
    atoms = Atoms(
        "OH",
        positions=[[0.15, 0.16, 0], [1.05, 0.16, 0]],
        cell=[1.5, 0.45, 0],
    )
    config = settings(
        cell={"visible": True, "color": "#00ff00", "line_width": 2},
        atoms=[{"selector": "all", "scale": 0.2, "color": "#ff0000"}],
        bonds=[{"between": ["all", "all"], "color": "#ff0000"}],
    )
    horizontal = pixels(atoms, config, tmp_path)
    config.transform.rotation = (0, 0, 90)
    vertical = pixels(atoms, config, tmp_path)
    for channel in (0, 1):
        rows, columns = np.where(
            (horizontal[..., channel] > 110) & (horizontal[..., 3] > 0)
        )
        assert np.ptp(columns) > np.ptp(rows) + 12
        rows, columns = np.where(
            (vertical[..., channel] > 110) & (vertical[..., 3] > 0)
        )
        assert np.ptp(rows) > np.ptp(columns) + 12


def test_shadow_attenuates_only_the_selected_light(tmp_path):
    atoms = Atoms("CO", positions=[(0, 0, 0), (-0.9, 0, 1)])
    config = settings(
        atoms=[
            {
                "selector": "all",
                "display_radius": "vdw",
                "scale": 1,
                "color": "#ffffff",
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
    full = pixels(atoms, config, tmp_path).mean(axis=(0, 1))
    config.lighting.lights["key"].shadow = True
    shadowed = pixels(atoms, config, tmp_path).mean(axis=(0, 1))
    red_loss, green_loss = (full - shadowed)[:2]
    assert red_loss > 1
    assert abs(green_loss) < red_loss / 4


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

    row = np.flatnonzero(thin_mask.any(axis=1))[0]
    styles = ("dashed", "dotted", "dash-dot")
    patterns = set()
    for style in styles:
        config.cell.line_style = style
        drawn = pixels(atoms, config, tmp_path)[row, :, 3] > 0
        assert 0 < drawn.sum() < thin_mask[row].sum()
        patterns.add(drawn.tobytes())
    assert len(patterns) == len(styles)
