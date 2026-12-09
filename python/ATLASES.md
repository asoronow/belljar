# Atlas files

The default atlas of the package is the adult mouse brain at 10 micrometres: the 2022 release of the Allen CCFv3 annotation, with a Nissl reference image on the same grid. Belljar keeps this atlas as files of its own. They are not part of the package. Belljar downloads them, checks each against the hash recorded below, and decodes each once into a cache that it reads from afterwards.

Every other atlas is served by BrainGlobe, which downloads and stores its own files. Among them are the atlases for young animals, described under "Young animals" below.

## Why this atlas and not BrainGlobe's

BrainGlobe's `allen_mouse_10um` carries the 2017 release of the Allen CCFv3 annotation. That release merges the strata of the hippocampal fields and the layers of the main olfactory bulb into their parent structures. The 2022 release labels them separately. About 6% of the labelled voxels differ between the two releases, and in slices through the olfactory bulb up to 65% differ. Counts made against the 2017 annotation have no rows for those structures.

The desktop app ships the 2022 annotation, as `annotation_10.nrrd`. The package reads the same file, so the two agree.

## The files

All three files are gzip NRRD volumes with the sizes 1320 x 800 x 1140 and a voxel size of 10 micrometres. Read with the default index order of `pynrrd`, each gives an array of shape (1320, 800, 1140) whose axes are anterior to posterior, dorsal to ventral, and medial to lateral across the whole brain. Index `i` along the first axis is the same coronal plane in every file.

Each file is downloaded from `https://storage.googleapis.com/belljar_updates/atlas/` followed by its file name.

### Allen CCFv3 annotation, 2022 release

The structure id of every voxel, as unsigned 32-bit integers. The ids reach 614454277, so they cannot be held in fewer bits or in a 32-bit float.

| | |
| --- | --- |
| Stored as | `annotation_10.nrrd` |
| Source | https://storage.googleapis.com/belljar_updates/atlas/annotation_10.nrrd |
| SHA-256 | `2c0f34a848211bf75bc23fa5a164f2f1dea0b8b6b12c439815e986702e2eba7b` |
| Size | 69514309 bytes (69.5 MB) |
| Licence | Allen Institute Terms of Use, https://alleninstitute.org/terms-of-use/ |

The file holds the 2022 release of the annotation of the Allen Mouse Brain Common Coordinate Framework (CCFv3), as distributed by the Allen Institute. BrainGlobe distributes the 2017 release. Its use is subject to the Allen Institute Terms of Use, https://alleninstitute.org/terms-of-use/. Cite it as:

Wang Q, Ding SL, Li Y, et al. (2020). The Allen Mouse Brain Common Coordinate Framework: A 3D Reference Atlas. Cell, 181(4), 936-953.e20. https://doi.org/10.1016/j.cell.2020.04.007

### Blue Brain averaged Nissl reference

The reference image the registration compares a section with, as unsigned 8-bit grey levels. It is the default reference, named `averaged_nissl` in the configuration.

| | |
| --- | --- |
| Stored as | `averaged_nissl_10.nrrd` |
| Source | https://storage.googleapis.com/belljar_updates/atlas/averaged_nissl_10.nrrd |
| SHA-256 | `783bf32089c5a93e60f922e8c7ec0ad15e94e4f37ade0315b1849dcd9380f9a8` |
| Size | 479037095 bytes (479.0 MB) |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ |

The file is derived from the averaged Nissl reference volume of this work, which the licence requires to be credited:

Piluso S, Verasztó C, Carey H, Delattre É, L'Yvonnet T, Colnot É, Romani A, Bjaalie JG, Markram H, Keller D (2024). An extended and improved CCFv3 annotation and Nissl atlas of the entire mouse brain. Zenodo, https://doi.org/10.5281/zenodo.14034334. Preprint: bioRxiv, https://doi.org/10.1101/2024.11.06.622212.

The original volume is licensed under Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/. Two changes were made to it for this file. Of its 1415 coronal planes, planes 35 to 1354 were kept, which are the 1320 planes on the grid of the annotation. Its intensities, which run from 0 to 59596, were rescaled linearly to 8 bits, with every nonzero voxel kept nonzero. The file is distributed under the same licence, and the same credit is written in the `content` field of its NRRD header.

The slide around the brain is not zero in this volume. It holds low grey levels, so a tissue mask cannot be taken as the nonzero voxels.

The volume is served as the file holds it. The align step stretches each slice it cuts from the reference by the 1st and 99th percentiles of the slice's own nonzero pixels before it registers a section against it.

### Single-brain Nissl reference

The Nissl reference the desktop app ships, imaged from one brain, as unsigned 8-bit grey levels. It is named `single_brain_nissl` in the configuration and is fetched only when the configuration asks for it.

| | |
| --- | --- |
| Stored as | `atlas_10.nrrd` |
| Source | https://storage.googleapis.com/belljar_updates/atlas/atlas_10.nrrd |
| SHA-256 | `e6db9ee2cd9a5a1fe60e9b6adddcd237bb3562431173e21d9e9e7116c81645b7` |
| Size | 390208800 bytes (390.2 MB) |
| Licence | Not recorded |

The source and the licence of this file are unknown to the package. Nothing in this repository records where the volume comes from or under which terms it may be passed on, so no credit is shown for it.

The same facts are kept in code, in `belljar.atlas.files`, which is what the application reads. The entries of the annotation and of the averaged Nissl carry a short form of the credits above, which `belljar atlas status` prints under the file and `atlas.status` returns as `credit`.

### Structure names

The names, acronyms, colours and hierarchy paths of the 1327 structures of the 2022 annotation are a data file of the package, `belljar/atlas/data/allen_ccfv3_2022_structures.json`. It was converted from `csv/structure_map.pkl` of this repository and is not downloaded. Id 0, which labels pixels that no structure was warped onto, is added when the file is loaded.

### Nissl intensity of each structure

The mean intensity of 687 structures in the adult Nissl reference is a data file of the package, `belljar/atlas/data/allen_ccfv3_2022_nissl_by_structure.json`, which maps a structure id to its mean on the 8-bit scale of the reference. The `painted` reference is made from it.

It was measured on the two files above, `averaged_nissl_10.nrrd` and `annotation_10.nrrd`. The mean of a structure is the sum of the grey levels of the Nissl volume over every voxel the annotation labels with the id of that structure, divided by the number of those voxels, rounded to four decimals. The voxels of a structure's parts do not count towards the structure, so only the 687 ids that label voxels have a mean, and id 0 has none. `scripts/measure_nissl_by_structure.py` makes the table from the two files:

```
python scripts/measure_nissl_by_structure.py --annotation ~/.belljar/nrrd/annotation_10.nrrd --nissl ~/.belljar/nrrd/averaged_nissl_10.nrrd --output nissl_by_structure.json
```

It checks both files against their registered SHA-256 and writes nothing but the output file.

The table is derived from the Blue Brain averaged Nissl reference, which is licensed under CC BY 4.0, and is distributed under the same licence with the credit given above. The text file beside it in the package, `allen_ccfv3_2022_nissl_by_structure.txt`, carries the credit, the licence and the method, so that they travel with the data.

## The painted reference

The reference named `painted` is made from the labels of an atlas and needs no reference image. It goes with any atlas, and it is what gives an atlas without a Nissl image something Nissl-like to register a section against.

A slice is painted when it is cut, from the labels of that slice. Every pixel takes the mean Nissl intensity of its structure. A structure that has none takes that of its nearest ancestor that has one, and the median of all the intensities when no ancestor has one. The slice is blurred with a Gaussian 15 micrometres wide (`BLUR_SIGMA_UM`), which is 1.5 pixels of a 10 micrometre atlas and 0.75 pixels of a 20 micrometre one, pixels outside the labels are set back to zero, and the slice is stretched like any other reference slice. No painted volume exists, in memory or on disk.

With `allen_ccfv3_2022_10um` and `painted`, only `annotation_10.nrrd` is read.

## Young animals

The adult atlas fits the sections of a young animal badly. `age_range` under `atlas` selects an atlas of the right age:

| `age_range` | Ages | Atlas |
| --- | --- | --- |
| `adult` (default) | P56 and older | The atlas `atlas_name` names, `allen_ccfv3_2022_10um` by default |
| `p28_55` | P28 to P55 | `demba_allen_seg_dev_mouse_p28_20um` |
| `p18_27` | P18 to P27 | `demba_allen_seg_dev_mouse_p21_20um` |
| `p11_17` | P11 to P17 | `demba_allen_seg_dev_mouse_p14_20um` |
| `p7_10` | P7 to P10 | `demba_allen_seg_dev_mouse_p8_20um` |
| `p4_6` | P4 to P6 | `demba_allen_seg_dev_mouse_p4_20um` |

The young atlases are the DeMBA developmental mouse brain atlases as BrainGlobe distributes them: 20 micrometre voxels, 705 x 400 x 570 of them, labelled with Allen CCFv3 structure ids. They have no Nissl image, so their default reference is `painted`. The table is `AGE_RANGE_ATLASES` in `belljar.config`.

An age range other than `adult` names its atlas by itself. Setting `atlas_name` beside it is refused, and the message says which of the two to change.

No hand-labelled sections of young animals exist to measure these alignments against, so how accurate they are is not known.

The axes of the young atlases run as those of the adult one: planes from the front of the brain to its back, rows from the top down, and the columns across. Their metadata calls them symmetric, and the left half of a half-brain section is cut at the middle column as in any atlas. The annotations are not mirror images of themselves, though: in the three measured (P4, P14 and P28, version 1.0) the midline lies one to three voxels, 20 to 60 micrometres, beside the middle column, so the half taken holds a sliver of the other hemisphere or lacks one of its own.

A young atlas is downloaded through BrainGlobe, into BrainGlobe's own directory (`~/.brainglobe` unless BrainGlobe is configured otherwise), the first time it is needed: by `belljar atlas fetch --age-range p4_6`, by `atlas.fetch` with `{"age_range": "p4_6"}`, or by the align step before its first section. BrainGlobe shows its own progress while it downloads. With `--no-fetch`, or `align.fetch_weights` off, the align step downloads no atlas and fails with a message that names the missing atlas and the command that fetches it; so does a download that cannot reach BrainGlobe. An atlas that is on disk is used as it is, and BrainGlobe is not asked for a newer version.

The DeMBA annotations label the strata of the hippocampal fields and the layers of the main olfactory bulb, as the 2022 release of the Allen annotation does, and the structure lists BrainGlobe ships with them do not name those 17 structures. Belljar names them from its own list of the 2022 structures; every structure the DeMBA lists do name is the same in both.

A position (`ap_position`) counts the coronal planes of one atlas, and a set of alignments says which: `positions_atlas`, in an estimates file and in the params of `pipeline.align`. It holds the `name` of the atlas, the number of its `planes`, and `first_plane` and `last_plane`, the first and the last plane that hold a label: the front and the back of the brain. The estimate step places every section in the adult atlas, `allen_ccfv3_2022_10um`, whose brain lies from plane 1 to plane 1319 of its 1320, and writes that into its file. Alignments that name no atlas are in the planes of the atlas of the run when the run is for an adult, whatever atlas that is: nothing is converted and nothing is marked. In a run for a young age range they are read as planes of that adult atlas, since nothing else places sections without saying where. A `positions_atlas` without the two planes is read with those of the adult atlas, and is refused when they do not fit into its planes. Plane 300 of a young atlas, which has 705 planes of 20 micrometres, is not plane 300 of the adult atlas.

When the align step runs on an atlas whose brain lies between other planes than the positions are stated in, it converts each position: the section keeps its share of the way from the front of the brain to its back. The align step finds the two ends of the brain of its atlas in the annotation, once for the run. Plane 660 of the adult atlas, half way through the brain, becomes plane 322 of the P4 atlas, whose brain lies from plane 69 to plane 575. A position off either end of the brain is carried on along the same line and held inside the volume. The angles are kept. This is how `belljar run --age-range p4_6` places its sections. An atlas of another name with as many planes and its brain between the same two is the same place, and nothing is converted. Neither are alignments stated in the planes of the atlas of the run itself, named as their `positions_atlas`. A `positions_atlas` that has the name of the atlas of the run and other planes, or its brain between other planes, contradicts it, and the step fails before any section is aligned. So does a run on an atlas whose annotation holds labels on fewer than two planes, which has no length of brain to place a section along.

The conversion compares the two ends of the brains and nothing in between. Brains of different ages do not grow evenly along their length, so a converted position is a first guess. The report of every section states the atlas of the run with its planes and the two ends of its brain under `slice.positions_atlas`, and the version BrainGlobe gives the atlas under `atlas.version`. The report of a converted section says so under `slice.converted_from`, with the atlas, its planes, the ends of its brain and the position stated, its `check_position` is true, and the warning of the run names the section.

The atlas slice of a young atlas has half as many pixels in each direction as one of the adult atlas. The limits the atlas cut works by on the atlas slice (`belljar.registration.atlas_cut`) are lengths in the brain, in micrometres, and are counted out in pixels of the slice in use from the voxel size of its atlas, so the cut of a young atlas is as wide in the brain as that of the adult one to within a pixel of its slice:

| Limit | Micrometres | Pixels at 10 micrometres | Pixels at 20 micrometres |
| --- | --- | --- | --- |
| Margin kept clear around an atlas ventricle (`VENTRICLE_MARGIN_UM`) | 190 | 19 | 9 |
| Square the hits of a tear are closed with (`CUT_CLOSING_UM`) | 70 | 7 | 3 |
| Width of the cut line (`CUT_WIDTH_UM`) | 50 | 5 | 3 |
| Area under which a band is dropped (`MIN_BAND_UM2`) | 6000 square | 60 | 15 |
| Length of skeleton under which a band is kept whole (`MIN_SKELETON_UM`) | 80 | 8 | 4 |
| Smoothing of the atlas the line is routed over (`RIDGE_SIGMA_UM`) | 15 | 1.5 | 0.75 |

The three widths become kernels, so each is the odd number of pixels nearest to it and at least one pixel; a width half way between two odd numbers takes the larger. The margin around a ventricle label on the section itself (`VENTRICLE_MARGIN_PX`, 19) is in pixels of the section image, which states no pixel size, and does not depend on the atlas.

## Choosing the atlas

The configuration selects the atlas under `atlas`:

| `atlas_name` | `reference_name` | What is read |
| --- | --- | --- |
| `allen_ccfv3_2022_10um` (default) | `default` (default) or `averaged_nissl` | `annotation_10.nrrd` and `averaged_nissl_10.nrrd` |
| `allen_ccfv3_2022_10um` | `single_brain_nissl` | `annotation_10.nrrd` and `atlas_10.nrrd` |
| `allen_ccfv3_2022_10um` | `painted` | `annotation_10.nrrd` |
| any BrainGlobe name, such as `allen_mouse_10um` | `default`, `painted`, or an additional reference of that atlas such as `nissl` | BrainGlobe's own files |

`default` is the primary reference of a BrainGlobe atlas, except for a DeMBA atlas (a name starting with `demba_allen_seg_dev_mouse_`), where it is `painted`. With an `age_range` other than `adult`, `atlas_name` stays at its default and the atlas is the one of the table under "Young animals".

A configuration saved with a BrainGlobe atlas name keeps loading and keeps using BrainGlobe.

An atlas and a reference that do not go together are refused when the configuration is loaded or changed, and the message says which setting to change. That covers `allen_ccfv3_2022_10um` with a reference it does not have, such as `nissl`, and a BrainGlobe atlas with `averaged_nissl` or `single_brain_nissl`. To move from one atlas to the other, set `atlas_name` and `reference_name` together, or set `reference_name` to `default` first.

## The slice of a section

The align step cuts one slice of the atlas for each section, along the plane the alignment of the section states. An alignment carries the position along the anterior-posterior axis (`ap_position`, in planes of the atlas its `positions_atlas` names, converted to the atlas in use when that is another), the tilts (`x_angle` and `y_angle`, in degrees), an in-plane rotation (`z_angle`), and three choices:

| Field | Values | Meaning |
| --- | --- | --- |
| `hemisphere` | `W` (default), `L` | The whole brain, or its left half: the first half of the columns of every plane, whatever the width of the atlas. |
| `region` | `A` (default), `C`, `NC` | All of the slice, the cerebrum alone, or everything but the cerebrum. The cerebrum is the structures under the ids in `cerebrum_parent_ids` of the atlas configuration. |
| `tilt_model` | `rotation` (default), `linear` | Which of the two tilt models below the position and the angles are stated in. |

The same position and angles are another plane under each tilt model, so an alignment has to be read in the model it was made in.

| Tilt model | The plane | Sampling |
| --- | --- | --- |
| `rotation` | A plane through the position at the centre of the image, turned by a rotation built from the three angles. The position is rounded to a whole plane. | The reference is interpolated between voxels, the annotation is read at the nearest voxel. |
| `linear` | Depth `ap_position + column * tan(x_angle) + row * tan(y_angle)`, so the position is that of the first row and column of the image. It has no in-plane rotation, and an alignment that states one is refused. | Both volumes are read at the nearest plane, a depth on a half going to the plane above. |

The estimate step writes its estimates in the `rotation` model, which is why an alignment without the field is read in it. The desktop app aligns in the `linear` model, and `belljar.io.project.migrate_pickle_alignment` marks the alignments it reads from a desktop app pickle accordingly.

A slice with no atlas in it is refused, and the section fails with a message that names its position and the planes of the atlas: a position or an angle that is not a finite number, a position outside the atlas under the `rotation` model, a plane that misses the brain, and a region the plane does not cross.

The slice is cut in this order: the hemisphere, the plane, the stretch of the reference slice described above, and the region mask. The code is `belljar.atlas.section_slice.slice_for_alignment`. Only the voxels near the plane are read from the memory-mapped volumes.

## Where the files are stored

The atlas files directory is `nrrd` under the Belljar home directory, which is `~/.belljar` unless `home_dir` is set in the configuration. With the default configuration the two files are:

```
~/.belljar/nrrd/annotation_10.nrrd
~/.belljar/nrrd/averaged_nissl_10.nrrd
```

This is the folder the desktop app keeps its atlas files in, under the same names. A file the desktop app has already downloaded is therefore found there. It is hashed once, and if it is the registered file it is used and never downloaded again.

The same directory holds `manifest.json`, which records every file that has been checked, in the format described in `MODELS.md`. A file whose size and modification time still match its record is used without being hashed again. The desktop app deletes this folder and creates it again when it updates its atlas files. The manifest goes with it, and the files are then hashed once more the next time they are used.

## The cache of decoded volumes

A gzip file cannot be memory-mapped, and decoding the annotation on every start would hold 4.8 GB in memory. So each volume is decoded once into an uncompressed file in the atlas cache directory. From then on the file is memory-mapped, and only the planes that are read are loaded from disk.

`belljar atlas fetch` decodes the volumes once their files are verified. A volume that is not in the cache when a pipeline step first reads it is decoded then, and the step waits for it. The align step checks both files and decodes both volumes before its first section, and shows the decode as its own progress.

The atlas cache directory is `atlas_cache` under the Belljar home directory. It is kept outside `nrrd` so that an update of the desktop app does not remove it. With the default configuration it holds:

```
~/.belljar/atlas_cache/annotation_10.<sha256>.c-order.npy        4815360128 bytes (4.8 GB)
~/.belljar/atlas_cache/averaged_nissl_10.<sha256>.c-order.npy    1203840128 bytes (1.2 GB)
```

That is 6.0 GB of disk for the default atlas. The single-brain Nissl adds another 1.2 GB if it is used.

A cache file is a NumPy `.npy` file. It is laid out in C order, so that a coronal plane is one contiguous run of the file: reading `annotation[i]` reads 3.6 MB, not the whole volume. The name of a cache file carries the SHA-256 of the file it was decoded from and the layout of its voxels. If another version of Belljar registers another file under the same name, or lays the cache out differently, the volume gets a new cache and the old one is removed.

Decoding takes time. On an Apple M3 Max the annotation took 17 seconds and the averaged Nissl 12 seconds, and each held about 350 MB of memory while it ran. Opening a volume that is already cached takes about a hundredth of a second. The log says at info level when a decode starts, naming the file, and when it ends, with the seconds it took, so a step that waits on one is explained there. Code that holds the provider can decode ahead of the first read with `prepare`, which takes a progress callback.

A cache is written under a name ending in `.part` and renamed when it is complete, so an interrupted decode leaves no file that would be read as a cache. If two processes decode the same volume at once and the second cannot move its file into place, it uses the cache the first one wrote. The cache directory can be deleted at any time. The volumes are decoded again the next time they are used.

## Commands

`belljar atlas status` lists the files the configured atlas needs, with their sizes and how each one stands, and under each file the credit it has. The states are the ones `belljar models status` reports: verified, unverified, wrong size and missing. Below the files it lists the atlas cache, with each volume as decoded or not decoded. It reads the directories and the manifest and changes nothing.

`belljar atlas fetch` makes the atlas ready to use. It downloads the files that are missing, showing progress on the terminal, and hashes the ones that are there and not yet verified. Once every file is verified it decodes each volume that is not in the cache yet, which takes longer than the check. The terminal then shows `Decoding` with the name of the file and how far along it is. Nothing is decoded while a file is missing or refused. The command exits with status 1 when a file could not be made ready or a volume could not be decoded.

With a BrainGlobe atlas configured, both commands list no files and say that BrainGlobe keeps its own. `belljar atlas fetch` then has BrainGlobe download the atlas when it is not on this machine, and `--age-range` makes it fetch the atlas of that age range in place of the configured one.

Both commands end with a table of the age ranges that says for each whether its atlas is on disk. For a BrainGlobe atlas that is whether its folder is in BrainGlobe's directory, which is read without loading BrainGlobe.

The JSON-RPC server offers the same two operations as `atlas.status` and `atlas.fetch`. Their results carry `atlas_name`, `reference_name` and `age_range` as the settings state them, `selected_atlas_name` and `selected_reference_name` (the atlas and the reference in use, with the age range and the default reference resolved), `age_ranges` (for every age range its `ages`, its `atlas_name` and `on_disk`), `atlas_files_dir`, `atlas_cache_dir` and `files`, and `atlas.fetch` adds `success` and `errors`. `atlas.fetch` takes `{"age_range": <name>}` to make the atlas of that age range ready in place of the configured one, without changing the settings; the download of a BrainGlobe atlas sends no progress notifications. Each entry of `files` describes the file as `models.status` does, adds `cache_path` and `cache_built`, and has `credit` when the file has one. `atlas.status` is answered at once. `atlas.fetch` is queued as a job, like a pipeline step, and needs a request id, which its `progress` notifications carry. While a file downloads, the notifications have the bytes received as `current` and the size of the file as `total`. While a volume is decoded, they carry the message `Decoding`, the name of the file and `into the cache`, with the passes over the file done as `current` and the passes needed as `total`. A `cancel` of the request stops a download between two chunks and a decode between two passes, and nothing unfinished is kept.

Code that needs the file paths calls `belljar.atlas.files.ensure_atlas_files(config)`. Code that wants the atlas ready ahead of its first use calls `belljar.atlas.prepare.prepare_atlas(config)`, which is what the fetch command runs. Code that needs the volumes calls `belljar.atlas.factory.create_atlas_provider(config)`, which returns the provider for whichever atlas is configured. The provider of the atlas files never downloads. When a file is missing it raises `AtlasFileUnavailableError`, and when a file is not the registered one it raises `AtlasFileMismatchError`. Both messages name the file and say to run `belljar atlas fetch`.

Downloads are checked in the way `MODELS.md` describes under "How a file is checked".

## Placing the files by hand

On a machine without network access the files can be copied into place.

1. On a machine with network access, download the source addresses given above for the annotation and for the reference you use, with a browser or with a command such as `curl -L -O https://storage.googleapis.com/belljar_updates/atlas/annotation_10.nrrd`. A machine that runs the desktop app already has `annotation_10.nrrd` and `atlas_10.nrrd` in its `~/.belljar/nrrd`.
2. Check each file against its SHA-256 above. Use `shasum -a 256 FILE` on macOS, `sha256sum FILE` on Linux, or `certutil -hashfile FILE SHA256` on Windows.
3. Copy the files to the atlas files directory of the target machine under the names given as "Stored as".
4. On the target machine, run `belljar atlas status`. The files should be listed as unverified.
5. Run `belljar atlas fetch`. With the files in place it downloads nothing: it hashes them, records the check in the manifest, decodes them into the cache, and lists them as verified and decoded.

Step 5 is optional. A file that has not been verified is hashed, and a volume that has not been decoded is decoded, the first time the atlas is read.

The cache does not have to be copied. It is built on the target machine and needs the free disk space given above.
