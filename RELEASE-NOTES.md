# Fabrica Insularum 0.12.3

**Every map a new world**

This release carries forward R3's river defaults, eight-tile map grid and offshore seabed taper. It incorporates ten December 4 generator fixes and six December 5 fixes.

- V4 pads ActiveMapGrid rows to the layout used by the game.
- M2 feathers the marine depth raster for smoother sea color transitions.
- M3 fits river mouths to the shoreline and removes stranded marine river props.
- V6 extends Kontor placement curves across eligible flat beaches.
- V7 cuts or repositions curves that would cross water.
- V8 checks island slot clearance against grid geometry. V9 extends the placement search across the map and protects fixed slots.
- V10 adds a matching start-coast curve to small volcanic islands while retaining the ordinary coastline.
- V11 exports small volcanic islands with the VM game-data layout and an empty active-map image.
- V13 moves generated islands inward when they breach the original DLC grid margins around the playable area. It can reposition neighboring slots to preserve clearance.
- V18 Kontor on small/medium/volcanic islands: object ids in OG sectors. Small, medium and volcanic islands number their objects by the original sector grid (island side / 64 sectors per row), so ships find the harbor curves.
- V19 Kontor on small, medium and volcanic islands: the start-coast direction is kept inside the window the game accepts (original value per island size when it falls outside), so the Kontor can be placed. Volcanic islands in the release map set are rebuilt from scratch with the full generator chain.
- Gallery click opens the selected island: a single click on a gallery card opens its class, seed and folder in Single island.
- Update notice: the app checks GitHub once a day for a newer release; no data besides a standard web request is sent; can be turned off in Settings. A newer version shows a dismissible notice with a Download button that opens the release page in the browser. Nothing is downloaded or installed automatically.
- Spring basins filled: the spring crater gets its own lake, like the original pool (S1). Craters whose rim has a notch get only that notch raised to the lake level first, then the lake (S2). All 38 spring craters of the 33 test-profile islands are filled (12 + 26).

The generator keeps these fixes enabled by default.

## Known issues

- Rocks on otherwise buildable land are cosmetic.
- Where a crater notch was raised, trees or props standing in that strip are not lifted and may look partly buried; the raised strip keeps the surrounding ground texture.
- The lake surface sits 5 cm below the river head; the small step can be visible at the river seam.
- On a few islands the outer side of a closed notch is steeper than the rim around it.
