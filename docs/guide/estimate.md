# Estimate

Before the atlas is fitted to a section, Bell Jar predicts where the section was cut: its position along the anterior to posterior axis of the atlas, and its cut angle. A predictor network evaluates the tissue and suggests the best fitting atlas section for each image.

The estimates are a starting point for [alignment](align.md), where each one is checked and fine-tuned to best match the tissue.

## Input

Section images stained with DAPI or Nissl, named and ordered as described in [Getting started](getting-started.md#naming-and-ordering-your-images).

## Options

| Option | What it does |
| --- | --- |
| Hemispheres | Whether the images are sections with both hemispheres or a single hemisphere. |
| Section spacing | Optional. The spacing between your sections in microns, which assists the prediction. |
