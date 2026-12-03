# Atlas files

The default atlas of the package is the adult mouse brain at 10 micrometres: the 2022 release of the Allen CCFv3 annotation, with a Nissl reference image on the same grid. Belljar keeps this atlas as files of its own. They are not part of the package. Belljar downloads them, checks each against the hash recorded below, and decodes each once into a cache that it reads from afterwards.

Every other atlas is served by BrainGlobe, which downloads and stores its own files. This document does not cover those.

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

The annotation is the work of the Allen Institute for Brain Science. Cite it as:

Wang Q, Ding SL, Li Y, et al. The Allen Mouse Brain Common Coordinate Framework: A 3D Reference Atlas. Cell. 2020;181(4):936-953.e20. doi:10.1016/j.cell.2020.04.007

The file holds the 2022 release of the annotation. BrainGlobe distributes the 2017 release.

### Blue Brain averaged Nissl reference

The reference image the registration compares a section with, as unsigned 8-bit grey levels. It is the default reference, named `averaged_nissl` in the configuration.

| | |
| --- | --- |
| Stored as | `averaged_nissl_10.nrrd` |
| Source | https://storage.googleapis.com/belljar_updates/atlas/averaged_nissl_10.nrrd |
| SHA-256 | `72dabaa32a76da52a75db727f3ab6f2cd085ced1026545f2533eecbf84441c08` |
| Size | 479036758 bytes (479.0 MB) |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ |

Credit, as the licence requires: this file is derived from the averaged Nissl reference volume of the Blue Brain CCFv3 augmented atlas, published by the Blue Brain Project and described in the preprint at https://doi.org/10.1101/2024.11.06.622212. The original volume is Zenodo record 14034334, https://zenodo.org/records/14034334, and is licensed under CC BY 4.0. It was changed in two ways to make this file. Of its 1415 coronal slices, slices 35 to 1354 were kept, which are the 1320 slices on the grid of the annotation. Its values, which run from 0 to 59596, were rescaled to 8 bits, with every nonzero voxel kept nonzero. The file is distributed under the same licence.

The slide around the brain is not zero in this volume. It holds low grey levels, so a tissue mask cannot be taken as the nonzero voxels.

### Single-brain Nissl reference

The Nissl reference the desktop app ships, imaged from one brain, as unsigned 8-bit grey levels. It is named `single_brain_nissl` in the configuration and is fetched only when the configuration asks for it.

| | |
| --- | --- |
| Stored as | `atlas_10.nrrd` |
| Source | https://storage.googleapis.com/belljar_updates/atlas/atlas_10.nrrd |
| SHA-256 | `e6db9ee2cd9a5a1fe60e9b6adddcd237bb3562431173e21d9e9e7116c81645b7` |
| Size | 390208800 bytes (390.2 MB) |
| Licence | Not recorded in this repository |

The same facts are kept in code, in `belljar.atlas.files`, which is what the application reads.

### Structure names

The names, acronyms, colours and hierarchy paths of the 1327 structures of the 2022 annotation are a data file of the package, `belljar/atlas/data/allen_ccfv3_2022_structures.json`. It was converted from `csv/structure_map.pkl` of this repository and is not downloaded. Id 0, which labels pixels that no structure was warped onto, is added when the file is loaded.

## Choosing the atlas

The configuration selects the atlas under `atlas`:

| `atlas_name` | `reference_name` | What is read |
| --- | --- | --- |
| `allen_ccfv3_2022_10um` (default) | `default` (default) or `averaged_nissl` | `annotation_10.nrrd` and `averaged_nissl_10.nrrd` |
| `allen_ccfv3_2022_10um` | `single_brain_nissl` | `annotation_10.nrrd` and `atlas_10.nrrd` |
| any BrainGlobe name, such as `allen_mouse_10um` | `default`, or an additional reference of that atlas such as `nissl` | BrainGlobe's own files |

A configuration saved with a BrainGlobe atlas name keeps loading and keeps using BrainGlobe. A configuration that names `allen_ccfv3_2022_10um` with a reference it does not have is refused when it is loaded.

## Where the files are stored

The atlas files directory is `nrrd` under the Belljar home directory, which is `~/.belljar` unless `home_dir` is set in the configuration. With the default configuration the two files are:

```
~/.belljar/nrrd/annotation_10.nrrd
~/.belljar/nrrd/averaged_nissl_10.nrrd
```

This is the folder the desktop app keeps its atlas files in, under the same names. A file the desktop app has already downloaded is therefore found there. It is hashed once, and if it is the registered file it is used and never downloaded again.

The same directory holds `manifest.json`, which records every file that has been checked, in the format described in `MODELS.md`. A file whose size and modification time still match its record is used without being hashed again. The desktop app deletes this folder and creates it again when it updates its atlas files. The manifest goes with it, and the files are then hashed once more the next time they are used.

## The cache of decoded volumes

A gzip file cannot be memory-mapped, and decoding the annotation on every start would hold 4.8 GB in memory. So each volume is decoded once, the first time it is asked for, into an uncompressed file in the atlas cache directory. From then on the file is memory-mapped, and only the planes that are read are loaded from disk.

The atlas cache directory is `atlas_cache` under the Belljar home directory. It is kept outside `nrrd` so that an update of the desktop app does not remove it. With the default configuration it holds:

```
~/.belljar/atlas_cache/annotation_10.<sha256>.npy        4815360128 bytes (4.8 GB)
~/.belljar/atlas_cache/averaged_nissl_10.<sha256>.npy    1203840128 bytes (1.2 GB)
```

That is 6.0 GB of disk for the default atlas. The single-brain Nissl adds another 1.2 GB if it is used.

A cache file is a NumPy `.npy` file. It is laid out so that a coronal plane is one contiguous run of the file: reading `annotation[i]` reads 3.6 MB, not the whole volume. The name of a cache file carries the SHA-256 of the file it was decoded from. If another version of Belljar registers another file under the same name, the new file gets a new cache and the old cache is removed.

The first decode takes time. On an Apple M3 Max the annotation took 17 seconds and the averaged Nissl 12 seconds, and each held about 350 MB of memory while it ran. Opening a volume that is already cached takes about a hundredth of a second. While a volume is decoded, the log reports it, and code that builds the provider itself can pass a progress callback.

A cache is written under a name ending in `.part` and renamed when it is complete, so an interrupted decode leaves no file that would be read as a cache. The cache directory can be deleted at any time. The volumes are decoded again the next time they are used.

## Commands

`belljar atlas status` lists the files the configured atlas needs, with their sizes and how each one stands. It reads the directory and the manifest and changes nothing. The states are the ones `belljar models status` reports: verified, unverified, wrong size and missing.

`belljar atlas fetch` downloads the files that are missing, showing progress on the terminal, and hashes the ones that are there and not yet verified. It exits with status 1 when a file could not be made ready. It does not decode the volumes. That happens the first time a pipeline step reads them.

With a BrainGlobe atlas configured, both commands list no files and say that BrainGlobe keeps its own.

The JSON-RPC server offers the same two operations as `atlas.status` and `atlas.fetch`. Their results carry `atlas_name`, `reference_name`, `atlas_files_dir` and `files`, and `atlas.fetch` adds `success` and `errors`. While a file downloads, the server sends its usual `progress` notifications with the bytes received as `current` and the size of the file as `total`.

Code that needs the file paths calls `belljar.atlas.files.ensure_atlas_files(config)`. Code that needs the volumes calls `belljar.atlas.factory.create_atlas_provider(config)`, which returns the provider for whichever atlas is configured. The provider of the atlas files never downloads. When a file is missing it raises `AtlasFileUnavailableError`, and when a file is not the registered one it raises `AtlasFileMismatchError`. Both messages name the file and say to run `belljar atlas fetch`.

Downloads are checked in the way `MODELS.md` describes under "How a file is checked".

## Placing the files by hand

On a machine without network access the files can be copied into place.

1. On a machine with network access, download the source addresses given above for the annotation and for the reference you use, with a browser or with a command such as `curl -L -O https://storage.googleapis.com/belljar_updates/atlas/annotation_10.nrrd`. A machine that runs the desktop app already has `annotation_10.nrrd` and `atlas_10.nrrd` in its `~/.belljar/nrrd`.
2. Check each file against its SHA-256 above. Use `shasum -a 256 FILE` on macOS, `sha256sum FILE` on Linux, or `certutil -hashfile FILE SHA256` on Windows.
3. Copy the files to the atlas files directory of the target machine under the names given as "Stored as".
4. On the target machine, run `belljar atlas status`. The files should be listed as unverified.
5. Run `belljar atlas fetch`. With the files in place it downloads nothing: it hashes them, records the check in the manifest, and lists them as verified.

Step 5 is optional. A file that has not been verified is hashed the first time the atlas is read.

The cache does not have to be copied. It is built on the target machine the first time the atlas is read, and needs the free disk space given above.
