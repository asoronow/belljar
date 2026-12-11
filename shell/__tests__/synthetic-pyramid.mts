// The meta of the tiles of a made-up section, as the server writes one, and 8-bit grayscale
// PNG tiles. The contract of the tiles holds the meta to what the real builder writes.
import { crc32, deflateSync } from "node:zlib";

/** The size and channels of a made-up section; tiles are 512 pixels unless `tileSize` says otherwise. */
export interface SyntheticSection {
  readonly width: number;
  readonly height: number;
  readonly channels: number;
  readonly tileSize?: number;
}

/** The size of one level of a pyramid, in pixels. */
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

/** The sizes of the levels: the full size, then halves rounded up, until one fits a tile. */
export function levelSizes(width: number, height: number, tileSize: number): LevelSize[] {
  const levels = [{ width, height }];
  for (let last = levels[0]; last !== undefined && (last.width > tileSize || last.height > tileSize); last = levels.at(-1)) {
    levels.push({ width: Math.max(1, Math.ceil(last.width / 2)), height: Math.max(1, Math.ceil(last.height / 2)) });
  }
  return levels;
}

/** The `meta.json` the server writes for the tiles of a section read from `source`. */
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
