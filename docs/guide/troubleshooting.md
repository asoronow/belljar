# Troubleshooting

## Setup

**A file is reported as wrong size, or is refused.** A model or atlas file whose size or hash is not the registered one is not used and is not deleted. Move the file away or delete it, and fetch the files again. See [Setup](setup.md#the-state-of-a-file).

**A file cannot be downloaded.** On a machine without network access, the files can be copied into place by hand. See [Setup](setup.md#placing-the-files-by-hand).

## Alignment

**The step warns that it ran without the model weights.** When a weight file is missing and cannot be fetched, every section is registered with the classical registration, which needs no weights. Fetch the weights and run the step again to register with them. See [Setup](setup.md#without-the-weights).

**Runs are slow.** Without a CUDA GPU the steps still run, and take much longer.

## Detection

**Long wait times.** Expect large images, over 1 GB, to take a long time to process even with single-pass object detection.

## Count

**Sections could not be paired.** Count matches the predictions of a section with its annotation by name, and stops when a file on either side has no partner or when two files name the same section; the message names the sections. Make sure that every image you ran detection on was aligned, that the stain image and the image with the cells carry the same name, and that the folders hold no duplicates and no extraneous files. See [Getting started](getting-started.md#naming-and-ordering-your-images).
