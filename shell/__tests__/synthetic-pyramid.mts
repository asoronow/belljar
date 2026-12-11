// A made-up section written as the tiles the server writes: a meta.json, and 8-bit
// grayscale PNG tiles for each channel and level. Used by the stand-in server and the tests.
import { mkdir, rename, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { crc32, deflateSync } from "node:zlib";

export interface SyntheticSection {
  readonly width: number;
  readonly height: number;
  readonly channels: number;
  readonly tileSize?: number;
}

export interface LevelSize {
  readonly width: number;
  readonly height: number;
}

function chunk(type: string, data: Buffer): Buffer {
  const body = Buffer.concat([Buffer.from(type, "latin1"), data]);
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length);
  const check = Buffer.alloc(4);
  check.writeUInt32BE(crc32(body));
  return Buffer.concat([length, body, check]);
}

/** An 8-bit grayscale PNG of rows of pixels. */
export function grayPng(width: number, height: number, pixels: Uint8Array): Buffer {
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header.set([8, 0, 0, 0, 0], 8);
  const rows = Buffer.alloc((width + 1) * height);
  for (let row = 0; row < height; row++) {
    rows.set(pixels.subarray(row * width, (row + 1) * width), row * (width + 1) + 1);
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", header),
    chunk("IDAT", deflateSync(rows, { level: 1 })),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

/** An 8-bit PNG with an alpha channel, of four bytes for each pixel. */
export function rgbaPng(width: number, height: number, pixels: Uint8Array): Buffer {
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header.set([8, 6, 0, 0, 0], 8);
  const stride = width * 4;
  const rows = Buffer.alloc((stride + 1) * height);
  for (let row = 0; row < height; row++) {
    rows.set(pixels.subarray(row * stride, (row + 1) * stride), row * (stride + 1) + 1);
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", header),
    chunk("IDAT", deflateSync(rows, { level: 1 })),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

/** The sizes of the levels: the full size, then halves rounded up, until one fits a tile. */
export function levelSizes(width: number, height: number, tileSize: number): LevelSize[] {
  const levels = [{ width, height }];
  for (let last = levels[0]; last !== undefined && (last.width > tileSize || last.height > tileSize); last = levels.at(-1)) {
    levels.push({ width: Math.max(1, Math.ceil(last.width / 2)), height: Math.max(1, Math.ceil(last.height / 2)) });
  }
  return levels;
}

function noise(x: number, y: number, seed: number): number {
  let hash = (Math.imul(x, 374_761_393) + Math.imul(y, 668_265_263) + Math.imul(seed, 2_147_483_647)) | 0;
  hash = Math.imul(hash ^ (hash >>> 13), 1_274_126_177);
  return ((hash ^ (hash >>> 16)) >>> 0) / 4_294_967_295;
}

/** How far inside the outline of the tissue a point is: above 0 inside, 1 at the middle. */
function inside(u: number, v: number): number {
  const lobes = 1 - ((u * u) / 0.2 + ((v - 0.04) * (v - 0.04)) / 0.15);
  const notch = (u * u) / 0.004 + ((v + 0.42) * (v + 0.42)) / 0.03;
  return notch < 1 ? Math.min(lobes, notch - 1) : lobes;
}

/**
 * The value of a channel at a point of the section. The first channel is a
 * stain of the whole tissue with a grain in it, the second is scattered
 * cells, and the third is bands that follow the outline.
 */
export function syntheticValue(channel: number, x: number, y: number, section: SyntheticSection): number {
  const u = x / section.width - 0.5;
  const v = y / section.height - 0.5;
  const depth = inside(u, v);
  if (depth <= 0) {
    return 0;
  }
  const edge = Math.min(1, depth * 12);
  switch (channel % 3) {
    case 0: {
      const grain = noise(Math.floor(x / 3), Math.floor(y / 3), 1);
      const ventricle = (u * u) / 0.012 + ((v + 0.05) * (v + 0.05)) / 0.004 < 1 ? 0.25 : 1;
      return Math.round(255 * edge * ventricle * (0.35 + 0.35 * depth + 0.3 * grain));
    }
    case 1: {
      const cell = 24;
      const cx = Math.floor(x / cell);
      const cy = Math.floor(y / cell);
      if (noise(cx, cy, 2) < 0.6) {
        return Math.round(18 * edge);
      }
      const dx = x - (cx + 0.2 + 0.6 * noise(cx, cy, 3)) * cell;
      const dy = y - (cy + 0.2 + 0.6 * noise(cx, cy, 4)) * cell;
      const glow = Math.exp(-(dx * dx + dy * dy) / 18);
      return Math.round(edge * (18 + 237 * glow));
    }
    default: {
      const band = 0.5 + 0.5 * Math.sin(depth * 38);
      return Math.round(255 * edge * (0.15 + 0.6 * band * band));
    }
  }
}

export function syntheticMeta(section: SyntheticSection, source: string): Record<string, unknown> {
  const tileSize = section.tileSize ?? 512;
  return {
    version: 1,
    source: { path: source },
    width: section.width,
    height: section.height,
    channels: section.channels,
    dtype: "uint16",
    tile_size: tileSize,
    levels: levelSizes(section.width, section.height, tileSize),
    display_range: Array.from({ length: section.channels }, (_channel, index) => [120 + index * 40, 4000 + index * 900]),
  };
}

/**
 * Write the tiles of a made-up section under `<folder>/tiles/<stem>`, in the
 * place of any that are there. They are written beside and moved in, so the
 * folder is gone for a moment, as when the server builds a section again.
 */
export async function writeSyntheticTiles(folder: string, stem: string, section: SyntheticSection, kept = "tiles"): Promise<void> {
  const tileSize = section.tileSize ?? 512;
  const target = join(folder, kept, stem);
  const building = join(folder, kept, `.${stem}.building`);
  await rm(building, { recursive: true, force: true });
  const levels = levelSizes(section.width, section.height, tileSize);
  for (let channel = 0; channel < section.channels; channel++) {
    for (const [level, size] of levels.entries()) {
      const directory = join(building, String(channel), String(level));
      await mkdir(directory, { recursive: true });
      const factor = 2 ** level;
      for (let row = 0; row * tileSize < size.height; row++) {
        for (let col = 0; col * tileSize < size.width; col++) {
          const width = Math.min(tileSize, size.width - col * tileSize);
          const height = Math.min(tileSize, size.height - row * tileSize);
          const pixels = new Uint8Array(width * height);
          for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
              pixels[y * width + x] = syntheticValue(
                channel,
                (col * tileSize + x + 0.5) * factor,
                (row * tileSize + y + 0.5) * factor,
                section,
              );
            }
          }
          await writeFile(join(directory, `${String(col)}_${String(row)}.png`), grayPng(width, height, pixels));
        }
      }
    }
  }
  await writeFile(join(building, "meta.json"), JSON.stringify(syntheticMeta(section, `${folder}/raw/${stem}.tif`)));
  await rm(target, { recursive: true, force: true });
  await rename(building, target);
}

/** The share of the height of the made-up tissue each region of a section keeps, from the top. */
export const REGION_ROWS: Readonly<Record<string, readonly [from: number, to: number]>> = { A: [0, 1], C: [0, 0.45], NC: [0.45, 1] };

/**
 * The outline of the made-up tissue as an image: opaque lines one pixel wide
 * on nothing. Only the rows of `kept`, a share of the height, hold tissue.
 */
export function syntheticOutlines(width: number, height: number, kept: readonly [number, number] = [0, 1]): Buffer {
  const pixels = new Uint8Array(width * height * 4);
  const within = (x: number, y: number): number => {
    if (y < kept[0] * height || y >= kept[1] * height) {
      return 0;
    }
    const depth = inside((x + 0.5) / width - 0.5, (y + 0.5) / height - 0.5);
    return depth <= 0 ? 0 : 1 + Math.floor(depth * 4);
  };
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const here = within(x, y);
      if (here !== within(x + 1, y) || here !== within(x, y + 1)) {
        pixels.set([255, 255, 255, 255], (y * width + x) * 4);
      }
    }
  }
  return rgbaPng(width, height, pixels);
}

/** The made-up tissue as the reference image of the atlas would show it, black outside the rows of `kept`. */
export function syntheticReference(width: number, height: number, kept: readonly [number, number] = [0, 1]): Buffer {
  const pixels = new Uint8Array(width * height);
  const section = { width, height, channels: 1 };
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      pixels[y * width + x] = y < kept[0] * height || y >= kept[1] * height ? 0 : syntheticValue(2, x + 0.5, y + 0.5, section);
    }
  }
  return grayPng(width, height, pixels);
}
