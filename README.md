![Fabrica Insularum - Every map a new world. A generated Latium island seen from above.](docs/images/hero.jpg)

# Fabrica Insularum - Every map a new world

Generate new islands and complete Latium maps from a seed, then play them as mods in **Anno 117: Pax Romana**.

[![Version 0.12.4](https://img.shields.io/badge/version-0.12.4-2b6574)](CHANGELOG.md#0124)
[![MIT License](https://img.shields.io/badge/license-MIT-6c7136)](LICENSE)
[![GitHub release downloads](https://img.shields.io/github/downloads/FenjaminBranklin/Fabrica-Insularum/total?label=downloads)](https://github.com/FenjaminBranklin/Fabrica-Insularum/releases)

**[Download Fabrica Insularum for Windows](https://github.com/FenjaminBranklin/Fabrica-Insularum/releases)**

Free, and it stays free. If you enjoy it, you can [support development on Ko-fi](https://ko-fi.com/marlkarx) ☕

## Features

- **Seeded islands.** Generate small (S), medium (M), large (L), and extra-large (XL) islands for Latium, with coasts, rivers, mountains, mines, and fertilities. *Prophecies of Ash* adds small (VS) and medium (VM) volcanic islands.
- **Larger Latium maps.** Build a 3072 x 3072 map with 50% more player island slots than the corresponding standard Chain 01 layout. The count excludes NPC slots and the fixed DLC continent.
- **A desktop GUI with an island gallery.** Browse generated islands, preview terrain, and open a seed with a click. Export a single island or a full map as a mod.
- **Local game data.** The app reads your own Anno 117 installation. The generator download contains no Ubisoft game files.

## Gallery

These are generator renders. Select an image for a larger view, or open the [gallery on GitHub](https://github.com/FenjaminBranklin/Fabrica-Insularum#gallery) from the release ZIP.

| XL-0007 | L-0005 | VM-0794 (volcanic) |
| --- | --- | --- |
| [![Extra-large Latium island with a broad interior and a pale, rocky coast](docs/images/latium-xl-0007.jpg)](docs/images/latium-xl-0007.jpg) | [![Large Latium island with steep ridges and a narrow northern headland](docs/images/latium-l-0005.jpg)](docs/images/latium-l-0005.jpg) | [![Medium volcanic island with dark rock, a crater lake and a river to the south coast](docs/images/volcanic-vm-0794.jpg)](docs/images/volcanic-vm-0794.jpg) |

## Requirements

- 64-bit Windows and a local installation of **Anno 117: Pax Romana**.
- *Prophecies of Ash* for volcanic islands and the DLC map variant. The base-game Latium variant works without it.
- A writable folder for the app and room for local game data, generated islands, and exports. See the disk-space guidance below.

## Install and play

1. Download `Fabrica-Insularum-0.12.4.zip` from [GitHub Releases](https://github.com/FenjaminBranklin/Fabrica-Insularum/releases).
2. Extract the whole ZIP to a writable folder with a short path, then run `Fabrica-Insularum.exe`.
3. On first start, let the wizard detect Anno 117. If prompted, select the game folder containing `maindata/config.rda`. The app reads the installation and prepares its local working data under `generator/work/`.
4. Close Anno 117 and generate an island or a map. When exporting, select the install and enable option. The app can activate its dedicated `inselgenerator` mod profile or enable the export in your existing active profile. It backs up the profile before editing it.
5. Launch Anno 117 and start a **new game in Latium**. For a full map export, select the generated **Inselgenerator Latium** entry in the Latium map type list. Single-island exports add candidates to the island pool.

The app checks GitHub once a day for release notices. You can turn the check off in Settings. The notice opens the release page in your browser when you select **Download**.

## Uninstall

1. Close the game and open **Installed mods** in Fabrica Insularum.
2. Select the exports you want to remove and choose **Uninstall (move away)**. The app moves their folders to its backup location and disables them in the active profile.
3. Switch back to your previous mod profile if you used `inselgenerator`. To remove the generator itself, delete its extracted application folder after keeping any exports, working data, or backups you want to retain.

## FAQ and troubleshooting

**Why can't I place a Kontor (Trading Post)?**

Regenerate and reinstall the island or map using 0.12.4, then start a fresh test game. Check that the generated mod is enabled and try the intended harbor coast. If the placement still fails, report the island class and seed, map type, game version, and a screenshot of the coast.

**Why was my seed rejected?**

The generator only exports islands that pass its quality checks against the original game. Many seeds fail at the moment, and a failed seed can take up to about 15 minutes. Try another seed. A faster generator with a higher acceptance rate is our top priority.

**Do I need a new game?**

Yes. The game places islands during world creation. Start a new Latium game after installing a map or changing its generated islands.

**Why is my map missing from the list?**

Check your active mod profile and enable every component of the exported map package. Choose Latium during new-game setup and restart the game after changing the profile.

**How much free disk space do I need?**

The app estimates space for each job and allows a 5 GB reserve. Its map-build estimate is about 10 GB for the base map and 14 GB for the DLC variant before the reserve. First-run inputs, existing exports, and backups also use disk space. Keep extra room and follow the app's free-space warning.

## Known issues

- **Many seeds are rejected, and building takes time.** Every island is checked against the original game's islands (build space, rivers, mines, harbours, Kontor coasts) before it is exported. Right now many seeds do not pass, especially small (S) islands: in our last test most random new S seeds were rejected, and a rejected seed can take up to about 15 minutes before the generator gives up. If that happens, try another seed. We are working on a speed and acceptance-rate fix at full speed; it is the top priority for the next update.
- Some rocks on buildable ground are cosmetic.
- A raised spring basin rim can partly bury nearby props or look steeper than the surrounding terrain.
- The small height step where a spring basin joins its river can be visible up close.

## Roadmap

- Check harbor placement across more seeds and future game updates.
- Refine river transitions and terrain detail around spring basins.
- Use player reports to improve first-run setup and map export.

## Credits and license

Fabrica Insularum is by **FenjaminBranklin**. Thanks to **Taludas** for TAMPER, the map editor used by the exporter, and to the Anno modding community for testing and feedback. The project code uses the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for bundled components.

To build from source or report an issue, see the [build guide](BUILD.md) and [contribution guide](https://github.com/FenjaminBranklin/Fabrica-Insularum/blob/HEAD/CONTRIBUTING.md).

## Disclaimer

Fabrica Insularum is an unofficial fan project and has no affiliation with or endorsement from Ubisoft. Anno and Ubisoft are trademarks of Ubisoft Entertainment. See the [legal notice](LEGAL.md) for details on local game data and generated mods.
