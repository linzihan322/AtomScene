# AtomScene

AtomScene is a declarative, interactive, and programmable tool for atomic structure visualization and rendering, designed for scientific figure preparation, batch rendering, and reproducible visualization workflows.

By separating atomic structures from rendering configurations, AtomScene aims to bridge interactive visualization and automated rendering through reusable, human-readable TOML configurations.

## Design Principles

- **Structure-independent** — Separate atomic structures from rendering configurations, allowing the same rendering rules to be applied to different structures.
- **Declarative** — Describe the desired visual appearance rather than the sequence of operations used to achieve it.
- **GUI-assisted** — Interactively explore and refine visualization settings, and save them as reusable configurations.
- **Python-first** — Provide core functionality through a Python API, with the GUI and CLI sharing the same underlying implementation.
- **Batch-native** — Support automated rendering of multiple structures and viewpoints by design.
- **AI-friendly** — Enable humans and AI agents to work with the same configuration language and rendering interfaces.

## Planned Features

- Atomic structure input through ASE.
- Declarative rendering configurations using TOML.
- Composable and reusable rendering templates.
- Flexible selector-based styling of atoms and bonds.
- High-performance 3D visualization powered by VTK.
- Interactive graphical interface for visualization and configuration editing.
- Standalone off-screen rendering.
- High-resolution image export with transparent backgrounds.
- Batch rendering of multiple structures and viewpoints.
- Visualization of periodic structures and trajectories.

## Development Status

AtomScene is currently under active development and is not yet ready for general use.

The configuration format, Python API, and command-line interface are subject to change.
