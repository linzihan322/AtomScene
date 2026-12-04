from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.data import chemical_symbols
from ase.io import read

from atomscene import Evaluator, RenderConfig
from atomscene.config import AtomConfig, BondingConfig

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def evaluate(structure, use=None, **declarations):
    config = RenderConfig(use=["default"] if use is None else use, **declarations)
    return Evaluator().evaluate(structure, config)


def test_partial_rules_validate_only_atoms_present():
    atoms = read(EXAMPLES / "co-ni111" / "POSCAR")
    config = RenderConfig(
        use=[],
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
            }
            for element, radius in (("Ni", 1.24), ("C", 0.76))
        ],
    )
    config.atoms.append(AtomConfig(selector="O", color="#9d3434", visible=False))
    evaluator = Evaluator()
    without_oxygen = Atoms(
        numbers=atoms.numbers[:-1],
        positions=atoms.positions[:-1],
    )
    assert len(evaluator.evaluate(without_oxygen, config).atoms) == len(without_oxygen)
    with pytest.raises(
        ValueError, match=rf"atom {len(atoms)} \(O\): missing covalent_radius"
    ):
        evaluator.evaluate(atoms, config)

    config.atoms[-1].covalent_radius = 0.66
    config.atoms[-1].material = "plain"
    oxygen = evaluator.evaluate(atoms, config).atoms[-1]
    assert (oxygen.covalent_radius, oxygen.color, oxygen.visible) == (
        0.66,
        "#9d3434",
        False,
    )


def test_disabled_declarations_and_undrawn_materials_are_validated():
    with pytest.raises(ValueError, match="selector"):
        RenderConfig(use=[], atoms=[{"selector": "index 0", "enabled": False}])
    with pytest.raises(ValueError, match="unknown material"):
        RenderConfig(
            use=["default"],
            atoms=[{"selector": "O", "enabled": False, "material": "missing"}],
        ).expanded()
    with pytest.raises(ValueError, match="atom 1 .*incomplete material"):
        evaluate(
            Atoms("O"),
            use=[],
            atoms=[
                {
                    "selector": "O",
                    "covalent_radius": 1,
                    "color": "#ff0000",
                    "visible": False,
                    "material": {"opacity": 0},
                }
            ],
        )


def test_nested_templates_can_move_or_flatten(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "color.toml").write_text(
        'use = []\n[[atoms]]\nselector = "O"\ncolor = "#115599"\n'
    )
    (source / "view").write_text(
        'use = ["default", "color.toml"]\n[camera]\nzoom = 1.5\n'
        '[materials.figure]\nbase = "matte"\nspecular = 0.15\n'
    )
    local = source / "figure.toml"
    local.write_text(
        'use = ["view"]\n[[atoms]]\nselector = "O"\n'
        'material = { base = "figure", opacity = 0.4 }\n'
        '[[atoms]]\nselector = "O"\ncolor = "#ff0000"\nenabled = false\n'
    )
    config = RenderConfig.load(local)
    config.camera.zoom = 1
    config.output.width = 480
    config.transform.translation = np.array([1, 2])
    atoms = Atoms("O")
    expected = Evaluator().evaluate(atoms, config)
    assert expected.atoms[0].color == "#115599"
    assert expected.atoms[0].material.opacity == 0.4
    assert expected.atoms[0].material.specular == 0.15
    assert expected.camera.zoom == 1
    assert expected.output.width == 480
    assert expected.transform.translation == (1, 2)
    for flatten in (False, True):
        target = config.save(tmp_path / f"{flatten}.toml", flatten=flatten)
        saved = RenderConfig.load(target)
        assert not saved.atoms[-1].enabled
        assert saved.use == ([] if flatten else ["source/view"])
        actual = Evaluator().evaluate(atoms, saved)
        assert actual.atoms == expected.atoms
        assert actual.camera == expected.camera
        assert actual.transform == expected.transform
        assert actual.output == expected.output


def test_structure_center_uses_cell_midpoint_only_for_periodic_structures():
    atoms = Atoms(
        "O", positions=[[0.2, 0.3, 0.4]], cell=[[4, 0, 0], [1, 6, 0], [0, 0, 8]]
    )
    assert evaluate(atoms).center.tolist() == [0.2, 0.3, 0.4]
    atoms.pbc = [True, False, False]
    assert evaluate(atoms).center.tolist() == [2.5, 3, 4]


def test_builtin_templates_lists_usable_names():
    names = RenderConfig.builtin_templates()
    assert names == (
        "default",
        "ball-and-stick",
        "ball",
        "vdw",
        "licorice",
        "jmol",
        "gaussview",
        "materials-studio",
    )
    for name in names:
        RenderConfig(use=[name]).expanded()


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
        RenderConfig.load(first).expanded()
    with pytest.raises(ValueError, match="a → b → a"):
        RenderConfig(
            use=[], materials={"a": {"base": "b"}, "b": {"base": "a"}}
        ).expanded()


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


def test_periodic_bonds_respect_pbc_and_round_trip(tmp_path):
    source = tmp_path / "periodic.toml"
    source.write_text(
        'use = ["default"]\n[[bonding]]\nbetween = ["all", "all"]\ncutoff = 0.4\n'
    )
    config = RenderConfig.load(source)
    atoms = Atoms(
        "H3",
        positions=[[0.12, 0.1, 0], [2.08, 9.9, 0], [9.92, 0.1, 0]],
        cell=[[10, 0, 0], [2, 10, 0], [0, 0, 0]],
        pbc=[False, True, False],
    )
    evaluator = Evaluator()
    for flatten in (False, True):
        saved = config.save(tmp_path / f"saved-{flatten}.toml", flatten=flatten)
        reloaded = RenderConfig.load(saved)
        bonds = evaluator.evaluate(atoms, reloaded).bonds
        assert [(bond.pair, bond.shift) for bond in bonds] == [((1, 2), (0, -1, 0))]
    atoms.pbc = False
    assert not evaluator.evaluate(atoms, config).bonds
    atoms.pbc[1] = True
    config.bonding.append(
        BondingConfig(between=("index 1", "index 2"), cutoff=0.4, periodic=False)
    )
    assert not evaluator.evaluate(atoms, config).bonds


def test_periodic_bonds_include_each_self_image_once():
    atoms = Atoms("H", cell=[0.5, 0, 0], pbc=[True, False, False])
    scene = evaluate(
        atoms,
        bonding=[{"between": ["all", "all"], "cutoff": 1.1}],
    )
    assert [(bond.pair, bond.shift) for bond in scene.bonds] == [
        ((1, 1), (1, 0, 0)),
        ((1, 1), (2, 0, 0)),
    ]


@pytest.mark.parametrize("palette", ["jmol", "gaussview", "materials-studio"])
def test_element_palettes_cover_the_periodic_table(palette):
    atoms = Atoms(chemical_symbols[1:])
    scene = evaluate(atoms, use=["default", palette])
    assert len(scene.atoms) == 118
    if palette != "jmol":
        reference = evaluate(atoms)
        assert [atom.covalent_radius for atom in scene.atoms] == [
            atom.covalent_radius for atom in reference.atoms
        ]
        assert [atom.color for atom in scene.atoms] != [
            atom.color for atom in reference.atoms
        ]
