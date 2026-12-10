# Working with annotations

If you want to use the annotations in your own workflows, you can open them with any program that reads TIFF images, or load them in Python with `tifffile`.

The annotation of a section is the file `Annotation_<section>.tif` in the `annotations` folder of your project. It is an image of 32-bit unsigned integers, of the same width and height as the section image. Each pixel is the Allen Atlas region id at that pixel of your aligned tissue. Each id is mapped to its region in the file `structure_graph.json`, in the `csv` folder of the repository.

Bell Jar uses the `id` field for its annotations, not the `atlas_id` field.

Some region ids are larger than 2,147,483,647. Keep the image as unsigned 32-bit integers: a program that converts it to signed integers or to floating point changes those ids.

```
import json
import tifffile

with tifffile.TiffFile("Annotation_MyBrain_s001.tif") as file:
    annotation = file.asarray()
    about = json.loads(file.pages.first.description)

# Do stuff with the annotation
```

`about` says what the file was made from: the name and version of the atlas, the width and height of the section image, the part of a section it shows (`W` for a whole section, `L` for the half on the left of the image, `R` for the half on its right), and the size of a pixel in micrometres when it was given. The same pixel size is in the resolution tags of the image.

The file is compressed without loss and stored in tiles, so a viewer can show part of a large section without reading all of it.

## Files of earlier versions

Earlier versions of Bell Jar wrote `Annotation_<section>.npy`, and the desktop app before them `Annotation_<section>.pkl`. Counting still reads both. Load an `.npy` file with `numpy.load("Annotation_MyBrain_s001.npy")`.

A `.pkl` file is a Python pickle. Opening a pickle with `pickle.load` runs whatever code the file carries, so open one only if you made it yourself. Bell Jar reads such a file as an array and nothing else, and refuses one that holds anything more.

## Detected cells

The cells detected in a section are in `<section>.json` in the `detections` folder: for each channel of the image, the box around each cell (left, top, right and bottom edge, in pixels) and the confidence of each detection. Earlier versions wrote `<section>.pkl`, which counting still reads in the same guarded way.
