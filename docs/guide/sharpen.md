# Sharpen

Sharpen takes a folder of flat images, applies an unsharp mask to each, and optionally performs adaptive histogram equalization. It helps remove the blur and the illumination artifacts that EFI (Extended Focus Imaging) processing and [max projection](max-projection.md) leave.

## Input

Flattened images in the TIFF file format. OME-TIFF works as well.

## Options

| Option | What it does |
| --- | --- |
| Radius | Defines the kernel size of the filter. A good starting point is 3 px. Higher values may begin to create undesirable artifacts, but may be necessary on very blurry images. |
| Amount | Weights how strongly the sharpness kernel is applied to the image. The default value is 2. |
| Histogram equalization | Optional. Performs adaptive histogram equalization on each image. |

## Output

One sharpened TIFF file for each input image.
