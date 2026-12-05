# Fabrica Insularum

**Every map a new world**

Fabrica Insularum is an unofficial, fan-made island and map generator for **Anno 117: Pax Romana**. It builds new
islands and complete Latium maps from a seed and exports them as regular game mods. With the *Prophecies of Ash*
DLC it also builds the enlarged map and volcanic islands.

> Requires your own copy of Anno 117. **No game files are included** in this repository or in the release ZIP.
> On first start the generator reads the data it needs read-only from your local installation.

## Features

- New islands in every size class (XL, L, M, S, small and medium volcanic) and complete new maps
- Island outlines, mountains, rivers, beaches, mines, fertilities and Kontor coasts built from the seed
- The same seed gives the same island for every user of a release
- Quality gates against statistics of the original islands before anything is exported
- Exports as a mod, installs into the mods folder and backs up the mod profile before changing it
- English and German user interface, island gallery with live preview

## Download

Get the ready-to-run Windows build from the [Releases](../../releases) page
(`Fabrica-Insularum-<version>.zip`). Extract the whole ZIP into a writable folder and start
`Fabrica-Insularum.exe`. The first-start wizard finds the game folder (or asks for the folder that contains
`maindata/config.rda`) and prepares the original data locally under `generator/work/`.

## Update notice

The app checks GitHub once a day for a newer release; no data besides a standard web request is sent; can be turned off in Settings. A newer version shows a dismissible notice; Download only opens the release page in the browser. Nothing is downloaded or installed automatically.

## Requirements

- Windows, 64-bit
- Anno 117: Pax Romana (Prophecies of Ash optional)

## Build from source

See [BUILD.md](BUILD.md). In short, with Python 3.14 for Windows:

```
python tools/build_release.py
```

## Repository layout

| Path | Content |
| --- | --- |
| `generator/` | generator code (Python), `Generator GUI/`, `selftest.py`, reference statistics in `refdata/` |
| `generator/vendor/` | bundled third-party code (TAMPER map editor, MIT) |
| `launcher/` | entry point of the frozen EXE |
| `tools/` | release builder and package scan |

## Legal

Unofficial fan project, not affiliated with or endorsed by Ubisoft. *Anno* and *Ubisoft* are trademarks of
Ubisoft Entertainment. See [RECHTSHINWEIS.md](RECHTSHINWEIS.md) (German/English legal notice) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Code under the [MIT License](LICENSE).
Release notes: [RELEASE-NOTES.md](RELEASE-NOTES.md).
