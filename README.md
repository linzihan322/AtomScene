# AtomScene

AtomScene is a declarative, interactive, and programmable tool for atomic structure visualization and rendering, designed for scientific figure preparation, batch rendering, and reproducible visualization workflows.

## Design Principles

- **Structure-independent** — Keep rendering configurations separate from structure data so the same rules can be applied to multiple structures.
- **Declarative** — Describe the intended appearance with rules for atoms, bonds, lighting, and framing.
- **GUI-assisted** — Design the GUI around interactive preview and editing, with styles saved to the same TOML format used for scripted rendering.
- **Python-first** — Put rendering in a shared Python API that the CLI and future interfaces can call.
- **Batch-native** — Make the rendering path reusable across structures and viewpoints in automated workflows.
- **AI-friendly** — Give people and AI agents the same documented configuration format and rendering interfaces.

## Render a structure

Run these commands from the project checkout.

```sh
uv sync
source .venv/bin/activate
atomscene render examples/co-ni111/POSCAR -c examples/co-ni111.toml -o figure.png
```

The CLI and `read_structure()` read the last frame and treat `@` in filenames literally. The CLI writes a PNG next to the input by default.

```python
from atomscene import RenderConfig, read_structure, render

atoms = read_structure("examples/co-ni111/POSCAR")
config = RenderConfig.load("examples/co-ni111.toml")
render(atoms, config=config, output="figure.png")
config.save("figure.toml", flatten=True)
```

Both entry points use the `default` template when no configuration is supplied. On headless Linux, use a VTK build with EGL or OSMesa and the corresponding system libraries. [PyVista installation guide](https://docs.pyvista.org/getting-started/installation.html)

## Style a scene

```toml
use = ["default"]

[[atoms]]
selector = "Ni"
scale = 1.006
material = "matte"

[[bonding]]
between = ["all", "all"]
calculate = false

[transform]
rotation = [-55, 0, 0]

[output]
width = 1600
height = 1200
transparent = true
```

### Templates and rule order

List built-in names or TOML paths in `use`. Paths are relative to the file that declares them. The `default` template and its dependencies supply all rendering settings, including element radii, materials, drawing styles, lighting, framing, and output. Append `gaussview` or `materials-studio` to replace the default Jmol colors. Append `ball`, `vdw`, or `licorice` to change the drawing style. For van der Waals spheres with hidden bonds, use `use = ["default", "vdw"]`. Python can list the public names in functional order with `RenderConfig.builtin_templates()`.

Each template applies once at its highest-priority occurrence. References closer to the root take priority over deeper ones. At the same depth, branches follow the priority of their parents, and later entries in each `use` list take priority. Root declarations apply last. Later rules override the fields they set. Use `enabled = false` to skip a rule or `visible = false` to hide its matching geometry. Hidden atoms can still participate in bonds.

In Python, `config.uses` returns a copy of the original top-level `use` list. Call `config.use("default", "vdw")` to replace it. Call `config.use()` or set `use = []` in TOML to use only local declarations.

Set overrides directly on the configuration, for example `config.camera.zoom = 1.5`. Templates load when you call `RenderConfig.load()` or `config.use()`. Call `config.refresh_templates()` to reload template files while keeping local overrides.

Saving writes the original references and local declarations. Relative paths resolve from the saved file's directory. Use `flatten=True` to export a standalone TOML file with inherited settings included.

Partial configurations can be loaded and saved. Evaluation requires complete settings for the scene and every atom and bond, including hidden ones. Cell styling is required only for structures with cell vectors.

If reading fails, `StructureReadError.source` gives the input path and `__cause__` preserves the original exception.

`ConfigError` identifies the source document, field path, and template reference chain through `source`, `field`, and `chain`. Configuration indices start at zero. An `EvaluationError` reports atom indices in `atoms`, `(first, second, shift)` entries in `bonds`, and missing settings in `fields`. Atom indices start at one. The integer cell offset `shift` applies to the second atom and is `(0, 0, 0)` for a direct bond.

### Atoms and bonds

A selector accepts an element, `all`, or one-based input indices such as `index 1 3 5`.

| Field             | Type  | Meaning                                                    |
| ----------------- | ----- | ---------------------------------------------------------- |
| `covalent_radius` | float | Covalent radius in Å, used for bonding                     |
| `vdw_radius`      | float | Van der Waals radius in Å                                  |
| `display_radius`  | str   | Radius source, one of `covalent`, `vdw`, or `bond`         |
| `scale`           | float | Scale factor for the drawn radius, ignored in `bond` mode. |

The `ball-and-stick` template selects `covalent`. Covalent and van der Waals radii are multiplied by `scale` for drawing. In `bond` mode the sphere diameter matches the widest attached bond, or the general bond width for an isolated atom.

The last enabled matching `[[bonding]]` rule determines whether a pair bonds. The distance must be strictly less than `cutoff` in Å or `radius_factor` times the sum of the covalent radii. Set `calculate = false` to exclude the pair. Bonding rules use the periodic axes from the input structure by default. Set `periodic = false` on a rule to use direct distances for matching pairs. A cross-boundary bond is drawn in two segments, one at each original atom.

`[[bonds]]` sets the drawing style. With `color = "atoms"`, the two endpoint colors meet halfway between the drawn sphere surfaces along the bond axis, including across periodic boundaries. Hidden or fully transparent atoms count as having zero radius. If the spheres touch or overlap, the colors meet halfway between the centers. `width` is the cylinder diameter in Å.

### Materials

Use `material = "matte"` in an atom or bond rule to select a named material. The built-in presets are `standard`, `matte`, and `glossy`. Define a reusable material in `[materials.name]` and set `base` to inherit from a preset or another named material. The fields you set override the inherited values.

```toml
use = ["default"]

[materials.substrate]
base = "matte"
diffuse = 0.65

[[atoms]]
selector = "Ni"
material = "substrate"

[[atoms]]
selector = "O"
material = { opacity = 0.85 }

[[bonds]]
between = ["C", "O"]
material = { base = "glossy", opacity = 0.65 }
```

Use an inline table to customize the material within one rule. In this example, oxygen keeps its earlier material settings and changes only `opacity`. The C–O bond takes its settings from `glossy` and overrides `opacity` for that bond rule. Phong materials use `ambient`, `diffuse`, `specular`, and `opacity` from 0 to 1, and `shininess` from 0 to 128.

### Lighting

Each `[lighting.lights.name]` defines a world-space ray `direction`, `color`, and `intensity`. Turn a light off with `enabled = false` or enable its shadows with `shadow = true`. Set `ambient_occlusion = true` in `[lighting]` to emphasize contact shading.

### View and cell

`[transform].rotation` rotates the structure about fixed X, Y, and Z axes in degrees. The pivot is the cell midpoint for periodic structures and the mean atom position otherwise. A two-component `translation` pans in the world XY plane in Å.

The camera looks along −Z with +Y up. Set `[camera].projection` to `"orthographic"` (`"o"`) or `"perspective"` (`"p"`). With zero translation and `zoom = 1`, the initial view fits the enclosing sphere of the visible geometry at any rotation. `zoom` magnifies this view.

Use `Scene.reset_view()` to restore the initial view. `Scene.fit_view()` fits the current rotation. Omit the selector to fit all visible geometry, including the cell outline. A later rotation can move geometry outside the fitted frame. Pass `config` to either method to write the new translation and zoom back for saving.

```python
from atomscene import Evaluator, RenderConfig, read_structure, render

atoms = read_structure("structure.xyz")
config = RenderConfig()
config.use("default")
scene = Evaluator().evaluate(atoms, config)
scene.fit_view("index 1 2", config=config)
config.save("view.toml")
render(atoms, config=config, output="detail.png")
```

Set `visible = true` in `[cell]` to show the cell edges. Set `color` to a hex color, `line_width` in pixels, and `opacity` from 0 to 1. Choose `solid` (default), `dashed`, `dotted`, or `dash-dot` for `line_style`. For patterned lines, `pattern_length` is the length of one repeat in Å. It defaults to one twelfth of the longest cell edge.

### Output

Set image dimensions in pixels with `width` and `height` in `[output]`. The `antialiasing` options are `fxaa`, `ssaa`, and `none`. Choose PNG, JPEG, TIFF, WebP, or BMP with the output filename. PNG, TIFF, and lossless WebP support a transparent background. JPEG uses quality 95 and full chroma resolution.

## Examples

- CO/Ni(111) uses a 4 × 4 surface cell with one adsorbed CO and draws touching spheres. [Structure](examples/co-ni111/POSCAR) · [Configuration](examples/co-ni111.toml)
- The periodic table displays the element palette from H to Og. [Structure](examples/periodic-table.xyz) · [Configuration](examples/periodic-table.toml)
