# Build Fabrica Insularum from source

Requirements: Windows 64-bit, [Python 3.14](https://www.python.org/) (Windows installer), internet access
for the pinned packages.

```
python tools/build_release.py
```

The builder

1. creates `.build/venv` with exactly the versions in `requirements-build.txt` (numpy, scipy, Pillow, moderngl,
   PyInstaller) - pinned so every build computes the same island for the same seed;
2. freezes `launcher/fabrica_insularum.py` with PyInstaller (one folder); the generator stays plain `.py` files
   in `dist/Fabrica-Insularum/generator/`;
3. copies the documents and the third-party licenses;
4. scans the package (`tools/scan_package.py`): no game file may be included (extensions and SHA-256 against
   `generator/refdata/game_files.json`);
5. writes `INVENTAR.txt` and `.build/Fabrica-Insularum-<VERSION>.zip`.

Options: `--build-python <python.exe>` reuses an existing environment with the pinned packages,
`--no-zip` stops after the dist folder.

## Run without building

With the packages of `requirements-build.txt` installed:

```
python "generator/Generator GUI/generator_gui.py"
python generator/selftest.py
```

`selftest.py` checks the interpreter, the packages, the game and mods folder detection and the mod-profile
activation on a temporary copy; it never changes the game, its mods folder or save games.

## Tests

The generator's unit and regression tests run against original island data that each user prepares from their own
installation; such data cannot be published, so those tests are not part of this repository. The release is checked
with `selftest.py` and the package scan above.
