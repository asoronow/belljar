# Troubleshooting

## Alignment

**Error: "Index out of range …"** This indicates a mismatch between the number of images present when the alignment began and the actual output. Once you start the process, do not modify the data until it has completed.

**Long wait times.** If an alignment takes unusually long to complete, for example more than 5 minutes for a single image, check the size of your images. For alignment, no image should be more than 2 MB in size.

**Frozen window.** The alignment window appears to freeze once alignment begins, to prevent modification once the process has started. If you are concerned that the process may have crashed, check the number of Python processes running in your operating system's equivalent of Task Manager.

## Detection

**Error: "Index out of range …"** This indicates a mismatch between the number of alignment files provided and the number of signal files. Make sure that you align every image you want to run detection on, and that the number of aligned images matches the number of images passed in for detection.

**Long wait times.** If detection takes unusually long to complete, for example more than 1 hour for a single image, check the size of your images. Expect large images, over 1 GB, to take a long time to process even with single-pass object detection.

## Adjustment

**Error: "Index out of range …"** This indicates a mismatch between the number of images and the number of alignments provided to the adjustment tool. Make sure the right files are passed to it, with no duplicates and no extraneous images.

## A window that does not appear

If a window you expect does not appear, it may be hidden or minimized. Check the taskbar or the dock.
