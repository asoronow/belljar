# Align

Align takes a folder of DAPI or Nissl-stained section images and helps you fit them to the Allen Brain Atlas CCFv3.

## Input

Section images with a background stain, named and ordered as described in [Getting started](getting-started.md#naming-and-ordering-your-images). Each must correspond directly to the image used for [cell detection](cell-detection.md): the stain image and the image with the cells carry the same name.

## Options

| Option | What it does |
| --- | --- |
| Each image shows | A whole section, the left half or the right half. The halves are named by where they lie in the image of a whole coronal section: a left half has the midline on its right edge. Which is the animal's left depends on how the section was mounted. |
| Section spacing | Optional. The spacing between your sections in microns, which assists the prediction. |

## Matching the atlas to each section

Alignment starts from the [estimate](estimate.md) of the cut angle and the position of each section. Each estimate is then tuned so that the atlas image best matches the section image.

- **Position and angle.** Move anterior to posterior through the reference atlas and adjust the cut angle until the atlas image matches the section.
- **Linked angles.** The cut angles are linked by default, so changing one changes all sections. To adjust a single section, unlink the angles.
- **Region.** If the cerebral cortex in a section is isolated from the midbrain, or the other way round, the two can be aligned alone by choosing the cerebrum only, or everything but the cerebrum.
- **Mask.** Normal tissue with a separation, such as a gap from mounting, is addressed by masking: erasing portions of the atlas image to better match the tissue and improve the alignment.

Work through the sections in order until the last one, then finish to write the results.

## Output

- Reference atlas slices
- A composite map for each section
- Raw annotation data, which [adjust](adjust.md) and [count](count.md) read

## While it runs

Do not modify the data while the alignment runs. If the model weights could not be fetched, the sections are registered without them: see [Troubleshooting](troubleshooting.md#alignment).
