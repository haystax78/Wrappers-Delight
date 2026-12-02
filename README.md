# Wrapper's Delight

Wrap a clean cage mesh onto any scan or sculpt by drawing matching curves on both. Wrapper's Delight aligns the cage to your curves, warps it smoothly through them and conforms it to the target surface. The result goes into a `Wrapped` shape key, so the original shape is always one slider away.

## Highlights

- **Two-view curve editor.** The cage and the target open side by side, either in a new window or in a split of your current viewport. Draw a curve on one mesh and the matching curve on the other.
- **Templates with guided placement.** Save a cage once, with its textured material and its curves. On a new target, import the template and the editor walks you through every curve, framing each one for you.
- **Per-curve Lock.** Pin a feature line (lid rim, lip line, jaw) exactly where you drew it while the rest of the surface relaxes.
- **Fast on dense meshes.** Targets with millions of faces open in under a second, and the curves redraw smoothly while you orbit.

## Drawing curves

- **Drag** to draw freehand, or **click** to place points. Placed points are joined by a smooth curve, and you can drag any point to adjust it.
- **Pick the point count** before confirming: use the scroll wheel, the arrow keys, or type a number.
- **Click a mesh border** to turn it into a curve.
- **One curve ahead.** After drawing a curve on one mesh, you're asked for its match on the other before starting a new one. The view waiting for that match gets a blue border.
- **Mirror X.** Strokes snap to the centre line and can't cross it. Finishing a curve on one side creates the mirrored pair automatically. A red line shows the centre on both meshes. **Tolerance** sets how close to the centre a point must be to snap onto it, as a percentage of each mesh's size. Set it in the sidebar next to Mirror X, or in the editor on the **± %** chip (scroll or drag left/right). While you adjust it, lighter lines show the band on both meshes. Editing a curve also edits its mirrored curve: moving, inserting or deleting a point, and changing the point count (in the editor or with **Samples** in the sidebar).
- **Edit tool.** Slide points along the surface, Ctrl+click to insert a point, X to delete.
- **View tools:**
  - Link Views, with sync in world space or per mesh
  - F to focus the surface under the cursor
  - per-view Wire and Texture toggles
  - X-Ray for curves
- **Private undo and redo** inside the editor. Closing the editor adds a single step to Blender's undo history.

## Templates

- **Save Template** stores the cage in the add-on's `templates` folder:
  - the mesh on its rest shape
  - its material, with the texture packed in
  - the cage side of every curve, including names, colours, point counts, Influence and Lock
- **Import Template** adds that cage to the open scene, sets it as the cage and restores the textured material. Its curves wait for their matches on the target.
- **Guided placement:**
  - each waiting curve is framed in turn on both meshes, from the same angle;
  - arrowheads show which way the template curve runs;
  - the curve you're working on is in colour and the others are in grey;
  - progress shows as "5 of 46".
- **Direction and mirrors are handled for you.** A target curve drawn the opposite way is reversed to match. With Mirror X on, each finished curve also fills in its mirror.
- **Back** reopens the previous curve so you can redraw it.

## Fitting

- **Presets:** Quick, Standard, Precise or Custom. The fit shows a live preview as it runs, and Esc stops it.
- **Conform to Surface** pulls the cage onto the target. Spacing stays even across creases such as the fold above the eyelid.
- **Exclude Group** keeps a vertex group as warped instead of snapping it, for example inner lips, eye sockets or a mouth bag. Vertices between the group and the nearest curves ease smoothly into the full wrap.
- **Lock** (per pair, 0–1) holds the whole drawn curve on its target curve while the fit relaxes. 1 keeps it exactly in place.
- **Influence** (per pair) sets how strongly a pair pulls the initial alignment.
- **Result panel:**
  - blend between Original and Wrapped;
  - bake the result to a new object;
  - remove the result.

## Texture Bake

A collapsed **Texture Bake** panel at the bottom of the sidebar moves image textures from one mesh's UV layout to the other's once the cage is wrapped.

- Add image files to the list, choose an **Output** folder, a file name **Suffix** (default `_baked`, so `skin.png` becomes `skin_baked.png`) and a direction: **Cage → Target** or **Target → Cage**.
- **Process** bakes every image with Cycles and saves it to the output folder. A progress bar in the panel advances after each image; **Esc** stops after the current one.
- The result keeps the source's **file format, resolution, bit depth, channels (including alpha) and color encoding**. Values are transferred as raw data, so sRGB textures, linear EXRs, normal maps and masks come out exactly as they went in, just re-laid out.
- **PSD and PSB** files (RGB or Grayscale, 8/16/32-bit) are supported. The merged image is baked and saved as a flat file with the same mode, bit depth, alpha and ICC profile. Layers and extra alpha channels beyond the first are not kept.
- Nothing is left behind in the .blend: every image, mesh and material the bake loads or creates is removed when it finishes.
- **Supersampling** (1×, 2×, 4×) bakes at a higher resolution and filters down for clean edges. **Margin** extends the islands past their UV borders. **Search Distance** sets how far off the surface the other mesh is looked for.
- **Resample** mode finds where every texel lands once and then samples each image through that, instead of baking every image. With **Use GPU** (on by default) it runs on the graphics card, usually taking seconds instead of minutes. If the GPU can't be used, it falls back to the CPU by itself.
- The cage is used in its full Wrapped shape. Each mesh's active UV map is used.

## Sidebar

- Pick the cage and the target. Below that is a pair list with colour, status, enable and hide controls, and an **eyedropper** to select a pair by clicking its curve in the viewport.
- Changing a pair's **Samples** respaces both of its curves evenly, using the same resampling as the editor.
- Reverse, mirror, clear one side and recolour pairs.
- Correspondences are drawn in the regular viewport too, and can be hidden from the panel header.

## Updates

- **Update checker.** When Blender starts, the add-on looks for a newer release here on GitHub. If it finds one, a notice appears under the panel title: **Update available · click to install**. One click downloads and installs the update, keeping your saved templates. Restart Blender to finish.
- Turn it off with **Check for Updates** in the add-on preferences. The preferences also have a **Check for Updates** button to check right away.
- The checker only goes online when Blender's **Preferences › System › Allow Online Access** is on.

## Requirements

- Blender 4.2 or newer. Developed and tested on Blender 5.3.
- No extra Python packages.

## Installation

1. Download the **wrappers_delight** zip from the [latest release](https://github.com/haystax78/Wrappers-Delight/releases/latest). It contains the `wrappers_delight` folder.
2. In Blender: **Edit › Preferences › Add-ons › Install from Disk…**, then choose the zip.
3. Enable **Wrapper's Delight**. The panel is in the 3D Viewport sidebar (**N**), under the **Wrapper's Delight** tab.

## Notes

- Files made with earlier development builds open as before: the scene data and operator names are unchanged. Older landmark data can be converted with **Convert Old Landmarks** in the sidebar.
- Saved templates can be large, because the texture is packed into the template's `.blend` file.

## Changelog

### 1.1.1

- **Mirror X Tolerance.** How close to the centre line a point must be to snap onto it is now adjustable, as a percentage of each mesh's size. Set it in the sidebar next to the new **Mirror X** toggle, or in the editor on the **± %** chip next to Mirror X (scroll, or drag left/right; Shift for finer steps). While you adjust it, lighter lines show the band on both meshes.
- **Centre points stay on the centre line.** Dragging a point with Mirror X on now locks it onto the centre line while the cursor is inside the band, and follows the cursor exactly outside it. Before, centre points slowly drifted off the surface and couldn't be pulled away from the centre.
- **Only the mirrored curve follows.** Moving a point near the centre no longer drags the ends of other, unrelated curves that happen to be close by. Only the matching point on the curve's own mirror moves with it.
- **Edits carry over to the mirrored curve.** With Mirror X on, deleting a point, Ctrl+clicking to insert one, and changing a curve's point count (in the editor, or with **Samples** in the sidebar) now do the same to its mirrored curve.

### 1.1

- **Texture Bake.** A new panel moves image textures from one mesh's UV layout to the other's once the cage is wrapped. Outputs keep the source's file format, resolution, bit depth, channels and colour encoding, and PSD/PSB files are supported. See **Texture Bake** above.
- **Resample mode, on the GPU.** Finds where every texel lands once and samples each image through that, instead of baking every image. With **Use GPU** (on by default) it runs on the graphics card: a test with two 4K images went from 106 seconds to under 2. If the GPU can't be used, it falls back to the CPU by itself.
- **Normal Angle.** Texture Bake skips surfaces facing away from the one being baked, such as back faces or the back of the ear behind the head.
- **Mirror X centre points.** In Edit mode, dragging a point on the centre line now also moves the end of its mirrored curve at the same spot.

### 1.0.1

- **Undo and redo while drawing.** Ctrl+Z and Ctrl+Shift+Z (or Ctrl+Y) now work while you place points and in the point-count preview. They step through placed, moved and removed points, and from the preview back to placing points. Undoing the last point removes the stroke, and redo brings it back.
- **Point count keeps the matching curve's shape.** Changing the point count while drawing a matching curve no longer distorts the curve already on the other mesh, including after accepting a curve, undoing and drawing it again. Going back to the original count restores the exact original points, and cancelling puts the curve back as it was.

### 1.0

- First release.
