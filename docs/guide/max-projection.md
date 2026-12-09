# Max projection

Max projection takes a folder of z-stacked single-channel images and flattens each into a single plane by keeping only the pixels of the greatest intensity. It is a fast way of "focusing" images that have focal depth.

It is a preprocessing step: it prepares images for the steps that follow, such as [cell detection](cell-detection.md).

## Input

Z-stacked images in the TIFF file format. OME-TIFF works as well.

## Output

One max-projected TIFF file for each input image.

## See also

[Sharpen](sharpen.md) helps remove blur and illumination artifacts that max projection leaves.
