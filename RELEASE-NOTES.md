# Fabrica Insularum 0.12.3

**Every map a new world**

This release carries forward R3's river defaults, eight-tile map grid and offshore seabed taper. It incorporates ten December 4 generator fixes and two December 5 fixes.

- V4 pads ActiveMapGrid rows to the layout used by the game.
- M2 feathers the marine depth raster for smoother sea color transitions.
- M3 fits river mouths to the shoreline and removes stranded marine river props.
- V6 extends Kontor placement curves across eligible flat beaches.
- V7 cuts or repositions curves that would cross water.
- V8 checks island slot clearance against grid geometry. V9 extends the placement search across the map and protects fixed slots.
- V10 adds a matching start-coast curve to small volcanic islands while retaining the ordinary coastline.
- V11 exports small volcanic islands with the VM game-data layout and an empty active-map image.
- V13 moves generated islands inward when they breach the original DLC grid margins around the playable area. It can reposition neighboring slots to preserve clearance.
- V18 Kontor on small/medium/volcanic islands: object ids in OG sectors. Small, medium and volcanic islands now number their objects by the original sector grid (island side / 64 sectors per row), so ships find the harbor curves.
- Gallery click opens the selected island: a single click on a gallery card opens its class, seed and folder in Single island.

The generator keeps these fixes enabled by default.

## Known issues

- The spring basin can be visible from behind.
- Rocks on otherwise buildable land are cosmetic.
