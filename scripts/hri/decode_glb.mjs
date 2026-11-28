// Rewrites a meshopt/KTX2-compressed GLB as a plain GLB (float attributes, PNG textures).
// Usage: node decode_glb.mjs <in.glb> <out.glb>
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import {
  ALL_EXTENSIONS,
  EXTMeshoptCompression,
  KHRMeshQuantization,
  KHRTextureBasisu,
} from '@gltf-transform/extensions';
import { dequantize } from '@gltf-transform/functions';
import { MeshoptDecoder } from 'meshoptimizer';
import sharp from 'sharp';

const [input, output] = process.argv.slice(2);
if (!input || !output) {
  console.error('usage: node decode_glb.mjs <in.glb> <out.glb>');
  process.exit(2);
}

const require = createRequire(import.meta.url);
const basisDir = join(dirname(require.resolve('three')), '../examples/jsm/libs/basis');
// The transcoder is a classic script inside an ESM package, so it cannot be require()d.
const loadBasis = new Function(
  'require',
  '__dirname',
  `${readFileSync(join(basisDir, 'basis_transcoder.js'), 'utf8')}; return BASIS;`,
)(require, basisDir);
const basis = await loadBasis({ wasmBinary: readFileSync(join(basisDir, 'basis_transcoder.wasm')) });
basis.initializeBasis();
const RGBA32 = 13;

async function ktx2ToPng(bytes) {
  const file = new basis.KTX2File(new Uint8Array(bytes));
  try {
    if (!file.isValid() || !file.startTranscoding()) throw new Error('invalid KTX2 texture');
    const width = file.getWidth();
    const height = file.getHeight();
    const rgba = new Uint8Array(file.getImageTranscodedSizeInBytes(0, 0, 0, RGBA32));
    if (!file.transcodeImage(rgba, 0, 0, 0, RGBA32, 0, -1, -1)) throw new Error('transcode failed');
    return sharp(Buffer.from(rgba), { raw: { width, height, channels: 4 } }).png().toBuffer();
  } finally {
    file.close();
    file.delete();
  }
}

await MeshoptDecoder.ready;
const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({ 'meshopt.decoder': MeshoptDecoder });
const doc = await io.read(input);
await doc.transform(dequantize());

for (const texture of doc.getRoot().listTextures()) {
  if (texture.getMimeType() !== 'image/ktx2') continue;
  texture.setImage(new Uint8Array(await ktx2ToPng(texture.getImage()))).setMimeType('image/png');
}
for (const extension of doc.getRoot().listExtensionsUsed()) {
  const name = extension.extensionName;
  if (
    name === EXTMeshoptCompression.EXTENSION_NAME ||
    name === KHRMeshQuantization.EXTENSION_NAME ||
    name === KHRTextureBasisu.EXTENSION_NAME
  ) {
    extension.dispose();
  }
}
await io.write(output, doc);
