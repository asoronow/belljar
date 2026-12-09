# Adjust

Adjust takes the annotations and the DAPI or Nissl section images from [alignment](align.md) and lets you correct the alignments by hand. It can also be used to look at signal images with the maps overlaid, as long as they have the same aspect ratio as the aligned images.

**Important:** this tool directly modifies the annotations. Work on a copy: make a new folder clearly labelled as adjustments, for example `Animal42_adjusted`, and copy the annotations from the alignment step into it, keeping their names.

A mouse, not a trackpad, is strongly advised.

## Input

- The section images, stain or signal
- The folder that holds the copy of the annotations

## What you can do

- See a section beside its map, and toggle an overlay of the map onto the section.
- Select a region on the section. The selected region, and the region under the cursor, are shown as you move.
- Paint modifications onto the annotation. Adjustment has to be allowed before any modification can be painted.
- Undo your changes one after another, and save them.
- Move to the next or the previous section when you finish one.

## Output

The modified annotations, in the folder you copied them to. Pass that folder to [count](count.md) in place of the alignment folder.
