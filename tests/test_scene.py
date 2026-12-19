import tomllib

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from atomscene import Evaluator, RenderConfig
from atomscene.config import AtomConfig, BondingConfig


def evaluate(structure, use=None, **declarations):
    config = RenderConfig(**declarations)
    config.use(*(["default"] if use is None else use))
    return Evaluator().evaluate(structure, config)


@pytest.fixture
def standalone_settings():
    return {
        "transform": {"rotation": [0, 0, 0], "translation": [0, 0]},
        "camera": {"projection": "o", "zoom": 1},
        "lighting": {"ambient_occlusion": False},
        "output": {
            "width": 640,
            "height": 480,
            "background": "#ffffff",
            "transparent": False,
            "antialiasing": "none",
        },
    }


def test_partial_rules_validate_only_atoms_present(standalone_settings):
    atoms = Atoms("NiCO", positions=[[0, 0, 0], [0, 0, 1.8], [0, 0, 3]])
    config = RenderConfig(
        **standalone_settings,
        materials={
            "plain": {
                "ambient": 1,
                "diffuse": 0,
                "specular": 0,
                "shininess": 1,
                "opacity": 1,
            }
        },
        atoms=[
            {
                "selector": element,
                "covalent_radius": radius,
                "color": "#778899",
                "material": "plain",
                "visible": True,
                "display_radius": "covalent",
                "scale": 1,
            }
            for element, radius in (("Ni", 1.24), ("C", 0.76))
        ],
    )
    config.atoms.append(
        AtomConfig(
            selector="O", color="#9d3434", visible=False, display_radius="covalent"
        )
    )
    evaluator = Evaluator()
    evaluator.evaluate(Atoms("NiC", positions=atoms.positions[:-1]), config)
    with pytest.raises(ValueError, match="missing covalent_radius"):
        evaluator.evaluate(atoms, config)

    config.atoms[-1].covalent_radius = 0.66
    config.atoms[-1].material = "plain"
    with pytest.raises(ValueError, match="missing scale"):
        evaluator.evaluate(atoms, config)
    config.atoms[-1].scale = 1
    oxygen = evaluator.evaluate(atoms, config).atoms[-1]
    assert (oxygen.covalent_radius, oxygen.color, oxygen.visible) == (
        0.66,
        "#9d3434",
        False,
    )
    config.atoms[-1].material = "missing"
    with pytest.raises(ValueError, match=r"atoms\[2\].material: unknown material"):
        evaluator.evaluate(atoms, config)


def test_disabled_declarations_and_undrawn_materials_are_validated(standalone_settings):
    with pytest.raises(ValueError, match="selector"):
        RenderConfig(atoms=[{"selector": "index 0", "enabled": False}])
    config = RenderConfig(
        atoms=[{"selector": "O", "enabled": False, "material": "missing"}],
    )
    with pytest.raises(ValueError, match="unknown material"):
        config.use("default")
    with pytest.raises(ValueError, match="atom 1 .*incomplete material"):
        evaluate(
            Atoms("O"),
            use=[],
            **standalone_settings,
            atoms=[
                {
                    "selector": "O",
                    "covalent_radius": 1,
                    "color": "#ff0000",
                    "visible": False,
                    "display_radius": "covalent",
                    "scale": 1,
                    "material": {"opacity": 0},
                }
            ],
        )


def test_missing_settings_are_checked_after_template_composition():
    atoms = Atoms("O", cell=[4, 4, 4])
    config = RenderConfig(camera={"projection": "p"})
    with pytest.raises(ValueError, match=r"camera.zoom.*cell.visible"):
        Evaluator().evaluate(atoms, config)
    config.use("default")
    scene = Evaluator().evaluate(atoms, config)
    assert scene.camera.projection == "perspective"
    assert scene.camera.zoom is not None
    assert scene.cell_style.visible is not None


def test_shared_templates_apply_once_and_preserve_saved_references(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "B.toml").write_text(
        '[[atoms]]\nselector = "O"\ncolor = "#115599"\nscale = 0.6\n'
        'material = "figure"\n'
    )
    (source / "C.toml").write_text(
        'use = ["default", "D.toml"]\n[camera]\nzoom = 1.5\n'
    )
    (source / "D.toml").write_text(
        '[[atoms]]\nselector = "O"\nscale = 0.8\n'
        '[camera]\nzoom = 1.2\n[materials.figure]\nbase = "matte"\nspecular = 0.15\n'
        "[lighting.lights.key]\nintensity = 0.42\n"
    )
    local = source / "A.toml"
    local.write_text(
        'use = ["default", "B.toml", "C.toml", "./C.toml", "C.toml"]\n'
        '[[atoms]]\nselector = "O"\n'
        'material = { base = "figure", opacity = 0.4 }\n'
        '[[atoms]]\nselector = "O"\ncolor = "#ff0000"\nenabled = false\n'
    )
    config = RenderConfig.load(local)
    atoms = Atoms("O")
    evaluator = Evaluator()
    assert evaluator.evaluate(atoms, config).camera.zoom == 1.5
    config.camera.zoom = 1
    config.output.width = 480
    config.transform.translation = np.array([1, 2])
    expected = evaluator.evaluate(atoms, config)
    oxygen = expected.atoms[0]
    assert oxygen.color == "#115599"
    assert oxygen.draw_radius == pytest.approx(0.6 * oxygen.covalent_radius)
    assert oxygen.material.opacity == 0.4
    assert oxygen.material.specular == 0.15
    default = evaluate(atoms)
    assert (
        expected.lighting.lights["key"].intensity
        == default.lighting.lights["key"].intensity
    )
    assert expected.camera.zoom == 1
    assert expected.output.width == 480
    assert expected.transform.translation == (1, 2)
    references = tomllib.loads(local.read_text())["use"]
    saved_elsewhere = config.save(tmp_path / "copy.toml")
    assert tomllib.loads(saved_elsewhere.read_text())["use"] == references
    saved_local = config.save(source / "copy.toml")
    flattened = config.save(tmp_path / "flattened.toml", flatten=True)
    for target, expected_references in ((saved_local, references), (flattened, [])):
        saved = RenderConfig.load(target)
        assert not saved.atoms[-1].enabled
        assert tomllib.loads(target.read_text())["use"] == expected_references
        actual = evaluator.evaluate(atoms, saved)
        assert actual.atoms == expected.atoms
        assert actual.camera == expected.camera
        assert actual.transform == expected.transform
        assert actual.output == expected.output

    config = RenderConfig.load(local)
    config.use("default", "D.toml", "B.toml", "C.toml")
    promoted = evaluator.evaluate(atoms, config)
    assert promoted.lighting.lights["key"].intensity == 0.42
    assert promoted.atoms[0].draw_radius == oxygen.draw_radius
    assert promoted.camera.zoom == 1.5


def test_refresh_applies_file_changes_only_after_success(tmp_path, monkeypatch):
    template = tmp_path / "colors.toml"

    def set_color(color):
        template.write_text(f'[[atoms]]\nselector = "O"\ncolor = "{color}"\n')

    set_color("#115599")
    config = RenderConfig()
    monkeypatch.chdir(tmp_path)
    config.use("default", "colors.toml")
    destination = tmp_path / "output"
    destination.mkdir()
    monkeypatch.chdir(destination)
    config.camera.zoom = 1.3
    set_color("invalid")
    with pytest.raises(ValueError, match=r"colors.toml[\s\S]*atoms\.0\.color"):
        config.refresh_templates()
    with pytest.raises(ValueError, match=r"use\[0\].*missing.toml"):
        config.use(str(tmp_path / "missing.toml"))

    set_color("#225588")
    evaluator = Evaluator()
    atoms = Atoms("O")
    assert evaluator.evaluate(atoms, config).atoms[0].color == "#115599"
    config.refresh_templates()
    scene = evaluator.evaluate(atoms, config)
    assert scene.atoms[0].color == "#225588"
    assert scene.camera.zoom == 1.3
    saved_file = config.save(tmp_path / "scene.toml")
    assert tomllib.loads(saved_file.read_text())["use"] == ["default", "colors.toml"]
    saved_config = RenderConfig.load(saved_file)
    assert evaluator.evaluate(atoms, saved_config).atoms[0].color == "#225588"

    config.use()
    saved = tomllib.loads(config.save(tmp_path / "local.toml").read_text())
    assert saved == {"use": [], "camera": {"zoom": 1.3}}


def test_explicit_palette_takes_precedence_over_earlier_indirect_use(tmp_path):
    source = tmp_path / "scene.toml"
    source.write_text('use = ["default", "gaussview", "jmol"]\n')
    atoms = Atoms("O")

    scene = Evaluator().evaluate(atoms, RenderConfig.load(source))
    jmol = evaluate(atoms, use=["default", "jmol"])

    assert scene.atoms[0].color == jmol.atoms[0].color


@pytest.mark.parametrize(
    ("declarations", "location"),
    [
        ("[camera]\nzoom = @\n", "line 2"),
        ("[camera]\nzoom = 0\n", "camera.zoom"),
        ('[materials.figure]\nbase = "absent"\n', "materials.figure.base"),
    ],
)
def test_load_reports_nested_template_error_source(tmp_path, declarations, location):
    root = tmp_path / "scene.toml"
    root.write_text('use = ["style.toml"]\n')
    (tmp_path / "style.toml").write_text('use = ["detail.toml"]\n')
    (tmp_path / "detail.toml").write_text(declarations)

    with pytest.raises(ValueError) as error:
        RenderConfig.load(root)

    assert "scene.toml use[0]" in str(error.value)
    assert "style.toml use[0]" in str(error.value)
    assert "detail.toml" in str(error.value)
    assert location in str(error.value)


def test_structure_center_uses_cell_midpoint_only_for_periodic_structures():
    atoms = Atoms(
        "O", positions=[[0.2, 0.3, 0.4]], cell=[[4, 0, 0], [1, 6, 0], [0, 0, 8]]
    )
    assert evaluate(atoms).center.tolist() == [0.2, 0.3, 0.4]
    atoms.pbc = [True, False, False]
    assert evaluate(atoms).center.tolist() == [2.5, 3, 4]


def test_builtin_templates_lists_usable_names():
    config = RenderConfig()
    for name in RenderConfig.builtin_templates():
        config.use(name)


def test_covalent_radius_is_numeric_and_display_radius_is_a_source():
    scene = evaluate(Atoms("CO"), atoms=[{"selector": "O", "covalent_radius": 0.7}])
    assert [atom.covalent_radius for atom in scene.atoms] == [0.76, 0.7]
    with pytest.raises(ValueError, match="covalent_radius"):
        AtomConfig(selector="C", covalent_radius="covalent")
    with pytest.raises(ValueError, match="display_radius"):
        AtomConfig(selector="C", display_radius=0.7)


def test_vdw_template_selects_vdw_radii_and_hides_bonds():
    atoms = Atoms("OHH", positions=[[0, 0, 0], [0.96, 0, 0], [-2.3, 0, 0]])
    scene = evaluate(
        atoms,
        use=["default", "vdw"],
        atoms=[{"selector": "H", "vdw_radius": 1.4, "scale": 0.85}],
    )
    assert [atom.covalent_radius for atom in scene.atoms] == [0.66, 0.31, 0.31]
    assert [atom.draw_radius for atom in scene.atoms] == pytest.approx(
        [1.5, 1.19, 1.19]
    )
    assert [(bond.pair, bond.visible) for bond in scene.bonds] == [((1, 2), False)]


def test_template_and_material_cycles_report_the_chain(tmp_path):
    first = tmp_path / "first.toml"
    first.write_text('use = ["second.toml"]\n')
    (tmp_path / "second.toml").write_text('use = ["first.toml"]\n')
    with pytest.raises(ValueError, match="first.toml.*second.toml.*first.toml"):
        RenderConfig.load(first)

    root = tmp_path / "root.toml"
    root.write_text('use = ["first.toml", "second.toml"]\n')
    with pytest.raises(ValueError, match="template cycle") as error:
        RenderConfig.load(root)
    assert "first.toml use[0]" in str(error.value)
    assert "second.toml use[0]" in str(error.value)

    config = RenderConfig(materials={"a": {"base": "b"}, "b": {"base": "a"}})
    with pytest.raises(
        ValueError, match=r"materials.b.base: material cycle: a → b → a"
    ):
        config.use()


def test_bonding_order_distances_and_display_radius():
    atoms = Atoms(
        "OHHH",
        positions=[[0, 0, 0], [0, 0, 0.9], [0, 1.1, 0], [0, 0, 4.7]],
        cell=[8, 8, 5],
        pbc=True,
    )
    scene = evaluate(
        atoms,
        use=["default", "licorice"],
        bonding=[
            {"between": ["H", "O"], "cutoff": 1.1, "periodic": False},
            {"between": ["index 2", "O"], "calculate": False},
        ],
        bonds=[{"between": ["index 3", "O"], "width": 0.4, "visible": False}],
        atoms=[{"selector": "index 3", "scale": 0.5}],
    )
    assert [(bond.pair, bond.width, bond.visible) for bond in scene.bonds] == [
        ((1, 3), 0.4, False)
    ]
    assert [atom.draw_radius for atom in scene.atoms] == pytest.approx(
        [0.2, 0.12, 0.2, 0.12]
    )


def test_periodic_bonds_respect_pbc_and_rule_override():
    config = RenderConfig(bonding=[{"between": ["all", "all"], "cutoff": 0.4}])
    config.use("default")
    atoms = Atoms(
        "H3",
        positions=[[0.12, 0.1, 0], [2.08, 9.9, 0], [9.92, 0.1, 0]],
        cell=[[10, 0, 0], [2, 10, 0], [0, 0, 0]],
        pbc=[False, True, False],
    )
    evaluator = Evaluator()
    bonds = evaluator.evaluate(atoms, config).bonds
    assert [(bond.pair, bond.shift) for bond in bonds] == [((1, 2), (0, -1, 0))]
    atoms.pbc = False
    assert not evaluator.evaluate(atoms, config).bonds
    atoms.pbc[1] = True
    config.bonding.append(
        BondingConfig(between=("index 1", "index 2"), cutoff=0.4, periodic=False)
    )
    assert not evaluator.evaluate(atoms, config).bonds


def test_periodic_bonds_include_each_self_image_once():
    atoms = bulk("Cu", "fcc", a=3.6)
    scene = evaluate(
        atoms,
        bonding=[{"between": ["all", "all"], "cutoff": 2.8}],
    )
    shifts = {bond.shift for bond in scene.bonds}
    assert len(scene.bonds) == len(shifts) == 6
    assert shifts.isdisjoint(tuple(-value for value in shift) for shift in shifts)
