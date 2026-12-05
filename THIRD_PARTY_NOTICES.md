# Third-party software / Fremdsoftware

| Component | Where | License |
|---|---|---|
| TAMPER – Taludas Anno 117 Map Template Editor (Python modules `rda_writer`, `models`, `mod_exporter`, `xml_io`, `config`, `settings`, … and `data/interpreter/a7tinfo.xml`), © 2026 Taludas, https://github.com/taludas/anno-117-map-editor | `generator/vendor/tamper-source/Anno-117-Map-Editor-main/` (full license text: `LICENSE` there) | MIT |
| `filedb_io.py` (identical to TAMPER's FileDB reader/writer) | `generator/vendor/island-feasibility/` | MIT (TAMPER) |
| Python 3.14 runtime | `_internal/` | PSF License 2.0 |
| NumPy | `_internal/numpy` | BSD-3-Clause (bundled OpenBLAS: BSD-3-Clause) |
| SciPy | `_internal/scipy` | BSD-3-Clause (bundled libraries: see `licenses/`) |
| Pillow | `_internal/PIL` | MIT-CMU (HPND) |
| ModernGL, glcontext | `_internal/moderngl`, `_internal/glcontext` | MIT |
| Tcl/Tk (tkinter) | `_internal/_tcl_data`, `_internal/_tk_data` | Tcl/Tk license (BSD-style) |
| PyInstaller bootloader | `Fabrica-Insularum.exe` | GPL-2.0 with the PyInstaller bootloader exception (distribution of the built program is permitted under any license) |

The license files shipped with these packages are copied to `licenses/` in the release folder by
`tools/build_release.py`.

`generator/vendor/new-island-generator/native_io.py` is the generator author's own code (MIT, see `LICENSE`).
