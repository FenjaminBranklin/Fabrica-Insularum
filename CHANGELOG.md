# Changelog

All notable changes to Fabrica Insularum are documented here. This changelog follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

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
