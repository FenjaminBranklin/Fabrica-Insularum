# Changelog

All notable changes to Fabrica Insularum are documented here. This changelog follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.12.4] - 2026-12-06

Bug fix release. Islands that generated without a crash in 0.12.3 come out the same in 0.12.4.

### Fixed

- A crashing terrain step is now reported as an error with its traceback instead of a rejected seed. A crashed attempt no longer uses up the attempt budget, and the seed stops at once if the same error happens twice in a row ([#1](https://github.com/FenjaminBranklin/Fabrica-Insularum/issues/1)).
- Stray files in `work/og-decoded` (for example `.DS_Store`, `desktop.ini` or `Thumbs.db`) are ignored with a warning instead of being loaded as islands. `prepare_data.py --check` lists them as a warning and still reports the installation as ready ([#2](https://github.com/FenjaminBranklin/Fabrica-Insularum/issues/2)).
- Fixed the spring basin crash `closed breach without lake` on XL seed 7: S2 skips a crater that already holds an S1 lake. An error in the spring step can no longer abort the export; the island is exported without that basin and a warning is logged ([#3](https://github.com/FenjaminBranklin/Fabrica-Insularum/issues/3)).
- Exporting an island again after the island check no longer fails with "mesh heights disagree". The check no longer writes spring basin files into the source build.

### Known issues

- Many seeds, especially small (S) islands, are rejected by the quality checks, and a rejected seed can take up to about 15 minutes. A speed and acceptance-rate fix is in progress.
- Rocks on otherwise buildable land may be cosmetic.
- Props near a raised spring basin rim can look partly buried, and the rim can be locally steeper.
- A small height step may be visible where a spring basin meets the river.

## [0.12.3] - 2026-12-06

### Added

- A dismissible update notice checks GitHub once a day and opens the release page on request. The check can be disabled in Settings.
- River springs now have their own filled basins (S1). Where a basin rim has a notch below the waterline, the generator raises that section before adding the lake (S2).

### Changed

- Carried forward the revised river defaults, eight-tile map grid, and offshore seabed taper. Marine depth transitions are smoother, and river mouths meet the shoreline more closely.
- The map builder checks island footprints against slot clearance and playable-area margins, while protecting fixed slots.

### Fixed

- Restored valid Kontor (Trading Post) placement on generated islands of every class. The exporter sets harbor AreaID `8193` below the pivot and lead-in of every Kontor curve, alongside the coast alignment and object sector fixes.
- Corrected the medium (M) island raster and padded active-map grid rows to match the game's expected layout.
- Aligned small volcanic islands' start coast and export layout with the game's requirements.
- A single click on a gallery card now opens the matching class, seed, and folder in **Single island**.

### Known issues

- Many seeds, especially small (S) islands, are rejected by the quality checks, and a rejected seed can take up to about 15 minutes. A speed and acceptance-rate fix is in progress.
- Rocks on otherwise buildable land may be cosmetic.
- Props near a raised spring basin rim can look partly buried, and the rim can be locally steeper.
- A small height step may be visible where a spring basin meets the river.
