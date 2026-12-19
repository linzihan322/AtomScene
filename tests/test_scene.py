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
    config = RenderConfig(
        **standalone_settings,
        atoms=[
            {
                "selector": "all",
                "visible": True,
                "display_radius": "covalent",
                "scale": 1,
                "color": "#778899",
                "material": {
                    "ambient": 1,
                    "diffuse": 0,
                    "specular": 0,
                    "shininess": 1,
                    "opacity": 1,
                },
            },
            {"selector": "Ni", "covalent_radius": 1.24},
            {"selector": "O", "visible": False},
        ],
    )
    evaluator = Evaluator()
    evaluator.evaluate(Atoms("Ni"), config)
    with pytest.raises(ValueError, match="covalent_radius"):
        evaluator.evaluate(Atoms("NiO"), config)

    config.atoms[-1].covalent_radius = 0.66
    oxygen = evaluator.evaluate(Atoms("NiO"), config).atoms[-1]
    assert not oxygen.visible
    assert oxygen.covalent_radius == 0.66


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
    with pytest.raises(ValueError) as error:
        Evaluator().evaluate(atoms, config)
    assert "camera.zoom" in str(error.value)
    assert "cell.visible" in str(error.value)
    config.use("default")
    scene = Evaluator().evaluate(atoms, config)
    assert scene.camera.projection == "perspective"
    assert scene.camera.zoom is not None
    assert scene.cell_style.visible is not None


def test_direct_template_reference_takes_priority_over_nested_use(tmp_path):
    (tmp_path / "D.toml").write_text("[output]\nwidth = 480\n")
    (tmp_path / "C.toml").write_text('use = ["default", "D.toml"]\n')
    root = tmp_path / "scene.toml"
    root.write_text('use = ["default", "C.toml"]\n')
    config = RenderConfig.load(root)
    atoms = Atoms("O")
    evaluator = Evaluator()
    assert (
        evaluator.evaluate(atoms, config).output.width == evaluate(atoms).output.width
    )
    config.use("default", "D.toml", "C.toml")
    assert evaluator.evaluate(atoms, config).output.width == 480


def test_template_references_and_flattened_rules_round_trip(tmp_path):
    (tmp_path / "style.toml").write_text(
        'use = ["default"]\n[materials.figure]\nbase = "matte"\nspecular = 0.15\n'
        '[[atoms]]\nselector = "O"\nmaterial = "figure"\n'
    )
    root = tmp_path / "scene.toml"
    root.write_text('use = ["style.toml", "./style.toml"]\n')
    config = RenderConfig.load(root)
    config.camera.zoom = 1.5
    config.transform.translation = np.array([1, 2])
    config.atoms.append(AtomConfig(selector="O", material={"opacity": 0.4}))
    config.atoms.append(AtomConfig(selector="O", enabled=False, visible=False))

    local = RenderConfig.load(config.save(tmp_path / "copy.toml"))
    flat = RenderConfig.load(config.save(tmp_path / "flat.toml", flatten=True))
    assert local.uses == ["style.toml", "./style.toml"]
    assert local.atoms == config.atoms
    assert flat.uses == []
    assert sum(rule.material == "figure" for rule in flat.atoms) == 1
    for saved in (local, flat):
        scene = Evaluator().evaluate(Atoms("O"), saved)
        oxygen = scene.atoms[0]
        assert oxygen.visible
        assert oxygen.material.specular == 0.15
        assert oxygen.material.opacity == 0.4
        assert scene.camera.zoom == 1.5
        assert scene.transform.translation == (1, 2)


def test_refresh_applies_file_changes_only_after_success(tmp_path, monkeypatch):
    template = tmp_path / "style.toml"
    template.write_text("[output]\nwidth = 480\n")
    monkeypatch.chdir(tmp_path)
    config = RenderConfig()
    config.use("default", "style.toml")
    config.camera.zoom = 1.3
    monkeypatch.chdir(tmp_path.parent)
    template.write_text("[output]\nwidth = -1\n")
    with pytest.raises(ValueError, match="output.width"):
        config.refresh_templates()

    template.write_text("[output]\nwidth = 640\n")
    evaluator = Evaluator()
    atoms = Atoms("O")
    assert evaluator.evaluate(atoms, config).output.width == 480
    config.refresh_templates()
    scene = evaluator.evaluate(atoms, config)
    assert scene.output.width == 640
    assert scene.camera.zoom == 1.3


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


def test_vdw_template_selects_vdw_radii_and_hides_bonds():
    atoms = Atoms("OHH", positions=[[0, 0, 0], [0.96, 0, 0], [-2.3, 0, 0]])
    scene = evaluate(
        atoms,
        use=["default", "vdw"],
        atoms=[{"selector": "H", "vdw_radius": 1.4, "scale": 0.85}],
    )
    baseline = evaluate(atoms)
    assert [a.covalent_radius for a in scene.atoms] == [
        a.covalent_radius for a in baseline.atoms
    ]
    oxygen, *hydrogens = scene.atoms
    assert oxygen.draw_radius == oxygen.vdw_radius
    assert all(h.draw_radius == pytest.approx(1.4 * 0.85) for h in hydrogens)
    assert [b.pair for b in scene.bonds] == [b.pair for b in baseline.bonds]
    assert scene.bonds and not any(b.visible for b in scene.bonds)


def test_template_and_material_cycles_report_the_chain(tmp_path):
    first = tmp_path / "first.toml"
    first.write_text('use = ["second.toml"]\n')
    (tmp_path / "second.toml").write_text('use = ["first.toml"]\n')
    root = tmp_path / "root.toml"
    root.write_text('use = ["first.toml", "second.toml"]\n')
    with pytest.raises(ValueError, match="template cycle") as error:
        RenderConfig.load(root)
    assert "first.toml use[0]" in str(error.value)
    assert "second.toml use[0]" in str(error.value)

    config = RenderConfig(
        materials={"metal": {"base": "glass"}, "glass": {"base": "metal"}}
    )
    with pytest.raises(ValueError, match="material cycle") as error:
        config.use()
    assert "metal" in str(error.value)
    assert "glass" in str(error.value)


@pytest.mark.parametrize("threshold", [{"cutoff": 1.0}, {"radius_factor": 1.0}])
def test_bond_distance_must_be_strictly_below_threshold(threshold):
    atoms = Atoms("OHH", positions=[[0, 0, 0], [0.999, 0, 0], [-1, 0, 0]])
    scene = evaluate(
        atoms,
        atoms=[{"selector": "all", "covalent_radius": 0.5}],
        bonding=[
            {"between": ["all", "all"], "cutoff": 1.5},
            {"between": ["H", "O"], **threshold},
        ],
    )
    assert [bond.pair for bond in scene.bonds] == [(1, 2)]


def test_bond_radius_uses_widest_attached_bond_or_general_width():
    atoms = Atoms("OHHH", positions=[[0, 0, 0], [0.9, 0, 0], [-0.9, 0, 0], [0, 0.9, 0]])
    scene = evaluate(
        atoms,
        use=["default", "licorice"],
        bonding=[
            {"between": ["all", "all"], "cutoff": 1.1},
            {"between": ["index 4", "O"], "calculate": False},
        ],
        bonds=[
            {"between": ["all", "all"], "width": 0.2},
            {"between": ["index 2", "O"], "width": 0.4, "visible": False},
            {"between": ["index 3", "O"], "width": 0.3},
        ],
        atoms=[{"selector": "O", "scale": 0.5}],
    )
    assert [(b.pair, b.visible) for b in scene.bonds] == [
        ((1, 2), False),
        ((1, 3), True),
    ]
    assert [atom.draw_radius for atom in scene.atoms] == pytest.approx(
        [0.2, 0.2, 0.15, 0.1]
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
