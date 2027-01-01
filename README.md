# UV Forge

Blender 5 add-on for game assets: UV unwrap, quad remesh, material atlases and Unreal Engine collision, one button each.

![Head unwrapped with a single seam down the back](docs/organic.png)
![Tire unwrapped along its hard edges](docs/hard_surface.png)
![Dense mesh remeshed to quads](docs/remesh.png)

## Install

Needs Blender 5.0 or newer.

1. Open **Edit › Preferences › Get Extensions** and allow online access if Blender asks
2. Open **Repositories** at the top right, press **+ › Add Remote Repository** and paste this URL:

   ```
   https://github.com/BerkTheGreed/UVForge2/releases/latest/download/index.json
   ```

3. Turn on **Check for Updates on Startup** and press **Create**
4. Search for **UV Forge** and press **Install**

New versions then show up in Blender. The zip on the [releases page](https://github.com/BerkTheGreed/UVForge2/releases/latest) also installs when you drop it into the Blender window, but that copy gets no updates. Remove it before you install from the repository.

## Use

Select your objects, open the **UV Forge** tab in the sidebar (N) of the 3D View or the UV Editor and press a button. **Alt+Shift+U** opens a pie menu. After a run, change its settings in Blender's **Adjust Last Operation** panel.

| Button | Result |
| --- | --- |
| Auto Unwrap | Seams, flat islands, even texel density and a packed layout |
| Remesh | Quads that follow the shape |
| Generate UCX | Unreal collision hulls named `UCX_<Object>_00`, `_01`, … |
| Combine Materials | 1 to 5 atlas materials in place of all the materials of an object |
| Export to Unreal | FBX files with their collision |

### Auto Unwrap

| Mode | For | Seams |
| --- | --- | --- |
| Hard Surface | Props, weapons, buildings | On hard edges. Islands stay upright, strips come out straight |
| Organic | Characters, creatures, cloth, rocks | Few and hidden, none across a face. Limbs come off at the body |
| My Seams | Meshes you marked yourself | Your own. Only parts that can't lie flat get another cut |
| Quick | Blockouts | Fast projection |

- **Fewer Seams / Less Stretch** sets what matters more
- **Front** is the side the model faces. Seams stay away from it
- **Live Seams**: mark or clear a seam in Edit Mode and only the islands it touches are unwrapped again
- **Fill Gaps**: islands grow into the space left after packing, visible ones first
- **Texel Density**: measure it, set it in px/m or even it out
- **Check** selects flipped, overlapping and out-of-bounds faces
- **Make Lightmap UV** adds a second UV map for Unreal lightmaps

### Guides

Markers that tell Hard Surface and Organic what is what. **Place on Model** lets you click them onto the mesh, **Auto** places them for you.

| Guide | Effect |
| --- | --- |
| Head, Torso, Bottom, Arms, Hands, Legs, Feet | One region per kind, with islands of its own |
| Part | One region per marker: a tabletop, a door, a wheel |
| Keep Clean | Stays in one piece and gets more texels |
| Seams Here | Seams prefer this area |
| Barely Seen | Gets less texture |
| Eyes, Nose, Mouth, Cheeks, Chin, Ears | Organic only, for a face that isn't found by itself |

Click adds a marker, drag moves it, right-click or X deletes it. 1 to 0 and - pick the kind, Ctrl+Wheel or [ ] sizes an area, A places automatically, Enter or Esc ends.

### Remesh

| Setting | Meaning |
| --- | --- |
| Density | Auto (as many quads as the shape needs), Count or Size |
| Adapt to Shape | Smaller quads where the surface curves |
| Symmetry | Auto keeps symmetric objects exactly symmetric |
| Also Keep | Edges marked sharp, material borders, UV seams |
| Keep Original | Stores a hidden copy that **Restore Original** brings back |

Materials, shading, vertex groups, colors and shape keys carry over.

### Generate UCX

| Shape | Hulls |
| --- | --- |
| Auto | Several that follow slopes, steps and openings |
| Single | One around everything. Stairs become a ramp |
| Box | One tight oriented box |
| Parts | One per loose part |

### Combine Materials

Bakes Base Color (opacity in its alpha), ORM, Normal and Emissive with Cycles to PNG or TGA files in `textures/` next to the .blend file. Normal maps are DirectX (Unreal) or OpenGL.

## Development

| Command | Does |
| --- | --- |
| `python tools/build.py` | Builds `dist/uv_forge-<version>.zip` from `uv_forge/` |
| `blender -b --factory-startup -P tests/run_tests.py [-- group ...]` | Runs the tests, all groups unless you name some |
| `blender -b --factory-startup -P tools/evaluate.py -- <model> <mode> <out.png>` | Runs one tool on a model and draws the result |

To release a version:

1. Raise `version` in `uv_forge/blender_manifest.toml` and build
2. Put the new zip alone in a folder and run `blender --command extension server-generate --repo-dir <folder>`, which writes `index.json` next to it
3. Attach both files to a GitHub release. Blender reads updates from the latest one

## License

[PolyForm Internal Use 1.0.0](LICENSE), extended to personal use. UV Forge is free to use, also for paid work, and what you make with it is yours. Only BerkTheGreed may sell it or give out copies: send others the link to this page.
