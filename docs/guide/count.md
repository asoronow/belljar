# Count

Count takes the raw cell location predictions and the raw annotations, and produces a count of the predicted labelled cells in each region of the experimental brain.

## Input

- The predictions from [cell detection](cell-detection.md)
- The annotations from [alignment](align.md). If you [adjusted](adjust.md) your annotations, use the adjusted ones.

Every image you ran detection on must have been aligned, and the number of aligned images must match the number of images passed in for detection.

## Output

A CSV file, `count_results.csv`, with one row for each section, region, hemisphere and channel. `hemisphere` is the side of the brain the cells map to in the atlas: `left` or `right`, meaning the left and the right of the animal. Bell Jar shows a section with the right of the animal on the left of the image, so cells on the left of the image are counted as `right`. The rows of the two sides of a region add up to the region. A row is `unknown` for cells that map to no place in the atlas, and for a section whose annotation was made by an earlier version, which does not state the sides.

## Other analysis tools

Two further tools exist beside Count. Isolate Regions is experimental and Collate Counts is a legacy tool; neither is for general use.
