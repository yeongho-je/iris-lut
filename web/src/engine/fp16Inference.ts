export interface ShaperSpec {
  ev_min: number
  ev_max: number
  toe_ev: number
}

export interface TensorMeta {
  shape: number[]
  dtype: string
  offset: number
  length: number
  count: number
}

export interface ModelManifest {
  model_id: string
  domain: 'cinema' | 'illust'
  shaper: ShaperSpec
  model_grid: number
  n_basis: number
  best_holdout_de: number
  baseline_holdout_de: number
  byte_length: number
  bin_file: string
  tensors: Record<string, TensorMeta>
}

export interface LoadedModel {
  manifest: ModelManifest
  weights: Record<string, Float32Array>
  nBasis: number
  modelGrid: number
  liftS: number
  gainS: number
  bwS: number
  matS: number
  fusionV2: boolean
  featureRev: number
  cumsumM: Float32Array
  sampleM: Float32Array
}

export interface InferOutput {
  size: number
  lutTable: Float32Array
  spline: number[][]
  optical: [number, number, number]
  inferMs: number
  synthesizeAtSize: (targetN: 17 | 33 | 65) => Float32Array
}

const PROXY_SIZE = 64
const SPLINE_KNOTS = 33
const SPLINE_SEGMENTS = 32
const LN_EPS = 1e-5
const TINT_SHADOW_LUMA = 0.15
const TINT_HIGH_LUMA = 0.55

function halfToFloat(h: number): number {
  const s = (h & 0x8000) >> 15
  const e = (h & 0x7c00) >> 10
  const f = h & 0x03ff
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024)
  if (e === 31) return f ? NaN : (s ? -1 : 1) * Infinity
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024)
}

function srgbToLinVal(x: number): number {
  const p = x > 0 ? x : 0
  return p <= 0.04045 ? p / 12.92 : Math.pow((p + 0.055) / 1.055, 2.4)
}

function linToSrgbVal(x: number): number {
  const c = x < 0 ? 0 : x > 1 ? 1 : x
  return c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055
}

class Shaper {
  readonly span: number
  readonly xToe: number
  readonly yToe: number
  readonly slope: number
  readonly yZero: number
  readonly ySpan: number
  readonly evMin: number

  constructor(spec: ShaperSpec) {
    this.evMin = spec.ev_min
    this.span = Math.max(2, spec.ev_max - spec.ev_min)
    this.xToe = Math.pow(2, spec.toe_ev)
    this.yToe = (spec.toe_ev - spec.ev_min) / this.span
    this.slope = 1 / (this.span * this.xToe * Math.log(2))
    this.yZero = this.yToe - this.slope * this.xToe
    this.ySpan = Math.max(1e-6, 1 - this.yZero)
  }

  forward(x: number): number {
    const safe = x > this.xToe ? x : this.xToe
    const logY = (Math.log2(safe) - this.evMin) / this.span
    const linY = this.slope * x + this.yZero
    const y = x <= this.xToe ? linY : logY
    return (y - this.yZero) / this.ySpan
  }

  inverse(sv: number): number {
    const y = sv * this.ySpan + this.yZero
    if (y <= this.yToe) return Math.max(0, (y - this.yZero) / this.slope)
    return Math.pow(2, Math.max(-24, Math.min(16, this.evMin + y * this.span)))
  }
}

export async function loadFp16Model(
  manifestUrl: string,
  onProgress?: (pct: number) => void,
): Promise<LoadedModel> {
  const mRes = await fetch(manifestUrl)
  if (!mRes.ok) throw new Error(`Failed to fetch manifest: ${mRes.status}`)
  const manifest = (await mRes.json()) as ModelManifest
  const baseUrl = manifestUrl.slice(0, manifestUrl.lastIndexOf('/') + 1)
  const bRes = await fetch(baseUrl + manifest.bin_file)
  if (!bRes.ok) throw new Error(`Failed to fetch weights: ${bRes.status}`)

  let buf: ArrayBuffer
  if (bRes.body && manifest.byte_length > 0 && onProgress) {
    const reader = bRes.body.getReader()
    const out = new Uint8Array(manifest.byte_length)
    let received = 0
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      if (value) {
        out.set(value, received)
        received += value.length
        onProgress(Math.min(100, Math.round((received / manifest.byte_length) * 100)))
      }
    }
    buf = out.buffer
  } else {
    buf = await bRes.arrayBuffer()
    onProgress?.(100)
  }

  const dv = new DataView(buf)
  const weights: Record<string, Float32Array> = {}
  for (const [name, meta] of Object.entries(manifest.tensors)) {
    const arr = new Float32Array(meta.count)
    let off = meta.offset
    for (let i = 0; i < meta.count; i++) {
      arr[i] = halfToFloat(dv.getUint16(off, true))
      off += 2
    }
    weights[name] = arr
  }

  const bankShape = manifest.tensors.basis_bank.shape
  const nBasis = bankShape[0]
  const modelGrid = bankShape[1]
  const sc = weights.arch_scales
  const liftS = sc ? sc[0] : 0.22
  const gainS = sc ? sc[1] : 0.55
  const bwS = sc ? sc[2] : 0.50
  const matS = sc ? sc[3] : 0.35
  const fusionV2 = Boolean(weights.fus_2_ln_g && weights.fus_skip_w)
  const featureRev = fusionV2 ? 2 : 1

  const cumsumM = new Float32Array(SPLINE_SEGMENTS * SPLINE_KNOTS)
  for (let i = 0; i < SPLINE_SEGMENTS; i++) {
    for (let j = i + 1; j < SPLINE_KNOTS; j++) {
      cumsumM[i * SPLINE_KNOTS + j] = 1
    }
  }

  const sampleM = new Float32Array(SPLINE_KNOTS * modelGrid)
  if (modelGrid === SPLINE_KNOTS) {
    for (let i = 0; i < SPLINE_KNOTS; i++) sampleM[i * modelGrid + i] = 1
  } else {
    for (let j = 0; j < modelGrid; j++) {
      const p = (j / (modelGrid - 1)) * (SPLINE_KNOTS - 1)
      const i0 = Math.min(Math.floor(p), SPLINE_KNOTS - 2)
      const f = p - i0
      sampleM[i0 * modelGrid + j] = 1 - f
      sampleM[(i0 + 1) * modelGrid + j] = f
    }
  }

  return { manifest, weights, nBasis, modelGrid, liftS, gainS, bwS, matS, fusionV2, featureRev, cumsumM, sampleM }
}

function boxFilter2D(src: Float32Array, w: number, h: number, radius: number): Float32Array {
  const k = Math.max(1, radius)
  const tmp = new Float32Array(w * h)
  const dst = new Float32Array(w * h)

  for (let y = 0; y < h; y++) {
    const row = y * w
    let sum = 0
    for (let dx = -k; dx <= k; dx++) {
      const cx = dx < 0 ? 0 : dx >= w ? w - 1 : dx
      sum += src[row + cx]
    }
    const inv = 1 / (2 * k + 1)
    tmp[row] = sum * inv
    for (let x = 1; x < w; x++) {
      const addX = Math.min(w - 1, x + k)
      const remX = Math.max(0, x - k - 1)
      sum += src[row + addX] - src[row + remX]
      tmp[row + x] = sum * inv
    }
  }

  const inv = 1 / (2 * k + 1)
  for (let x = 0; x < w; x++) {
    let sum = 0
    for (let dy = -k; dy <= k; dy++) {
      const cy = dy < 0 ? 0 : dy >= h ? h - 1 : dy
      sum += tmp[cy * w + x]
    }
    dst[x] = sum * inv
    for (let y = 1; y < h; y++) {
      const addY = Math.min(h - 1, y + k)
      const remY = Math.max(0, y - k - 1)
      sum += tmp[addY * w + x] - tmp[remY * w + x]
      dst[y * w + x] = sum * inv
    }
  }
  return dst
}

function guidedSoftSaliency(guide: Float32Array, rawSal: Float32Array, w: number, h: number, radius: number, eps = 2e-3): Float32Array {
  const n = w * h
  const ii = new Float32Array(n)
  const ip = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    ii[i] = guide[i] * guide[i]
    ip[i] = guide[i] * rawSal[i]
  }
  const meanI = boxFilter2D(guide, w, h, radius)
  const meanP = boxFilter2D(rawSal, w, h, radius)
  const corrI = boxFilter2D(ii, w, h, radius)
  const corrIP = boxFilter2D(ip, w, h, radius)
  const a = new Float32Array(n)
  const b = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const varI = Math.max(0, corrI[i] - meanI[i] * meanI[i])
    const covIP = corrIP[i] - meanI[i] * meanP[i]
    const ai = covIP / (varI + eps)
    a[i] = ai
    b[i] = meanP[i] - ai * meanI[i]
  }
  const meanA = boxFilter2D(a, w, h, radius)
  const meanB = boxFilter2D(b, w, h, radius)
  const out = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const v = meanA[i] * guide[i] + meanB[i]
    out[i] = v < 0 ? 0 : v > 1 ? 1 : v
  }
  return out
}

function areaDownsampleTo64(
  srcLin: Float32Array,
  srcSal: Float32Array,
  srcW: number,
  srcH: number,
): { lin: Float32Array; sal: Float32Array } {
  const N = PROXY_SIZE
  const lin = new Float32Array(N * N * 3)
  const sal = new Float32Array(N * N)
  const sx = srcW / N
  const sy = srcH / N

  for (let oy = 0; oy < N; oy++) {
    const y0 = oy * sy
    const y1 = (oy + 1) * sy
    const iyStart = Math.floor(y0)
    const iyEnd = Math.min(srcH, Math.ceil(y1))
    for (let ox = 0; ox < N; ox++) {
      const x0 = ox * sx
      const x1 = (ox + 1) * sx
      const ixStart = Math.floor(x0)
      const ixEnd = Math.min(srcW, Math.ceil(x1))
      let rSum = 0, gSum = 0, bSum = 0, sSum = 0, wSum = 0
      for (let iy = iyStart; iy < iyEnd; iy++) {
        const wy = Math.min(y1, iy + 1) - Math.max(y0, iy)
        if (wy <= 0) continue
        const row = iy * srcW
        for (let ix = ixStart; ix < ixEnd; ix++) {
          const wx = Math.min(x1, ix + 1) - Math.max(x0, ix)
          if (wx <= 0) continue
          const wt = wx * wy
          const pi = row + ix
          rSum += srcLin[pi * 3] * wt
          gSum += srcLin[pi * 3 + 1] * wt
          bSum += srcLin[pi * 3 + 2] * wt
          sSum += srcSal[pi] * wt
          wSum += wt
        }
      }
      const inv = wSum > 0 ? 1 / wSum : 1
      const oi = oy * N + ox
      lin[oi * 3] = rSum * inv
      lin[oi * 3 + 1] = gSum * inv
      lin[oi * 3 + 2] = bSum * inv
      const sv = sSum * inv
      sal[oi] = sv < 0 ? 0 : sv > 1 ? 1 : sv
    }
  }
  return { lin, sal }
}

function buildProxyAndStats(imgData: ImageData, sh: Shaper, featureRev: number): { img: Float32Array; stats: Float32Array } {
  const N = PROXY_SIZE
  const srcW = imgData.width
  const srcH = imgData.height
  const src = imgData.data
  const fullCount = srcW * srcH
  const fullLin = new Float32Array(fullCount * 3)
  const fullGuide = new Float32Array(fullCount)
  const fullRawSal = new Float32Array(fullCount)

  // Step 1: Linearize full-resolution buffer and build spatial saliency prior (matches Python features.py)
  const denY = Math.max(1, srcH - 1)
  const denX = Math.max(1, srcW - 1)
  for (let y = 0; y < srcH; y++) {
    const ny = (y / denY - 0.46) / 0.36
    const row = y * srcW
    for (let x = 0; x < srcW; x++) {
      const nx = (x / denX - 0.5) / 0.28
      const pi = row + x
      const si = pi * 4
      const r = srgbToLinVal(src[si] / 255)
      const g = srgbToLinVal(src[si + 1] / 255)
      const b = srgbToLinVal(src[si + 2] / 255)
      fullLin[pi * 3] = r
      fullLin[pi * 3 + 1] = g
      fullLin[pi * 3 + 2] = b
      fullGuide[pi] = linToSrgbVal(0.2126 * r + 0.7152 * g + 0.0722 * b)
      const centerPrior = Math.exp(-0.5 * (nx * nx + ny * ny))
      const warmChroma = Math.max(0, Math.min(1, (r - g) * 2.5)) * Math.max(0, Math.min(1, (g - b) * 3))
      fullRawSal[pi] = Math.max(0, Math.min(1, 0.65 * centerPrior + 0.35 * warmChroma))
    }
  }

  // Step 2: Edge-preserving Fast Box Guided Filter on the full-resolution saliency map
  const radius = Math.max(4, Math.floor(Math.min(srcH, srcW) / 24))
  const fullSal = guidedSoftSaliency(fullGuide, fullRawSal, srcW, srcH, radius, 2e-3)

  // Step 3: Exact box-area downsample in Linear RGB (matches cv2.INTER_AREA)
  const { lin, sal } =
    srcW === N && srcH === N
      ? { lin: fullLin, sal: fullSal }
      : areaDownsampleTo64(fullLin, fullSal, srcW, srcH)

  const total = N * N
  const shRgb = new Float32Array(total * 3)
  for (let i = 0; i < total; i++) {
    shRgb[i * 3] = sh.forward(lin[i * 3])
    shRgb[i * 3 + 1] = sh.forward(lin[i * 3 + 1])
    shRgb[i * 3 + 2] = sh.forward(lin[i * 3 + 2])
  }

  const img = new Float32Array(4 * total)
  for (let i = 0; i < total; i++) {
    img[i] = Math.max(0, Math.min(2, shRgb[i * 3]))
    img[total + i] = Math.max(0, Math.min(2, shRgb[i * 3 + 1]))
    img[2 * total + i] = Math.max(0, Math.min(2, shRgb[i * 3 + 2]))
    img[3 * total + i] = sal[i]
  }

  const softHist = (useCenter: boolean): Float32Array => {
    const h = new Float32Array(64)
    let wSum = 1e-6
    for (let i = 0; i < total; i++) {
      const w = useCenter ? sal[i] : 1 - sal[i]
      wSum += w
      const r = Math.max(0, Math.min(1, shRgb[i * 3])) * 3
      const g = Math.max(0, Math.min(1, shRgb[i * 3 + 1])) * 3
      const b = Math.max(0, Math.min(1, shRgb[i * 3 + 2])) * 3
      const r0 = Math.min(2, Math.floor(r))
      const g0 = Math.min(2, Math.floor(g))
      const b0 = Math.min(2, Math.floor(b))
      const fr = r - r0, fg = g - g0, fb = b - b0
      for (let dr = 0; dr <= 1; dr++) {
        const wr = dr ? fr : 1 - fr
        for (let dg = 0; dg <= 1; dg++) {
          const wg = dg ? fg : 1 - fg
          for (let db = 0; db <= 1; db++) {
            const wb = db ? fb : 1 - fb
            h[(r0 + dr) * 16 + (g0 + dg) * 4 + (b0 + db)] += w * wr * wg * wb
          }
        }
      }
    }
    for (let k = 0; k < 64; k++) h[k] /= wSum
    return h
  }

  const zoneMoments = (useCenter: boolean): Float32Array => {
    const out = new Float32Array(24)
    let wSum = 0
    for (let i = 0; i < total; i++) wSum += useCenter ? sal[i] : 1 - sal[i]
    const uniform = wSum < 1e-4
    const den = uniform ? total : wSum
    const mean = [0, 0, 0]
    for (let i = 0; i < total; i++) {
      const wn = (uniform ? 1 : (useCenter ? sal[i] : 1 - sal[i])) / den
      mean[0] += shRgb[i * 3] * wn
      mean[1] += shRgb[i * 3 + 1] * wn
      mean[2] += shRgb[i * 3 + 2] * wn
    }
    const v = [0, 0, 0]
    const h1 = [0, 0, 0], h2 = [0, 0, 0], h3 = [0, 0, 0], h4 = [0, 0, 0], h5 = [0, 0, 0]
    let chMean = 0, satRatio = 0
    for (let i = 0; i < total; i++) {
      const wn = (uniform ? 1 : (useCenter ? sal[i] : 1 - sal[i])) / den
      const r = shRgb[i * 3], g = shRgb[i * 3 + 1], b = shRgb[i * 3 + 2]
      v[0] += (r - mean[0]) ** 2 * wn
      v[1] += (g - mean[1]) ** 2 * wn
      v[2] += (b - mean[2]) ** 2 * wn
      h1[0] += Math.max(0, 0.25 - r) * wn; h1[1] += Math.max(0, 0.25 - g) * wn; h1[2] += Math.max(0, 0.25 - b) * wn
      h2[0] += Math.max(0, 0.50 - r) * wn; h2[1] += Math.max(0, 0.50 - g) * wn; h2[2] += Math.max(0, 0.50 - b) * wn
      h3[0] += Math.max(0, r - 0.50) * wn; h3[1] += Math.max(0, g - 0.50) * wn; h3[2] += Math.max(0, b - 0.50) * wn
      h4[0] += Math.max(0, r - 0.75) * wn; h4[1] += Math.max(0, g - 0.75) * wn; h4[2] += Math.max(0, b - 0.75) * wn
      h5[0] += Math.max(0, r - 0.90) * wn; h5[1] += Math.max(0, g - 0.90) * wn; h5[2] += Math.max(0, b - 0.90) * wn
      const ch = Math.max(r, g, b) - Math.min(r, g, b)
      chMean += ch * wn
      if (ch > 0.2) satRatio += wn
    }
    let chVar = 0
    for (let i = 0; i < total; i++) {
      const wn = (uniform ? 1 : (useCenter ? sal[i] : 1 - sal[i])) / den
      const ch = Math.max(shRgb[i * 3], shRgb[i * 3 + 1], shRgb[i * 3 + 2]) - Math.min(shRgb[i * 3], shRgb[i * 3 + 1], shRgb[i * 3 + 2])
      chVar += (ch - chMean) ** 2 * wn
    }
    out.set([mean[0], mean[1], mean[2], Math.sqrt(Math.max(0, v[0])), Math.sqrt(Math.max(0, v[1])), Math.sqrt(Math.max(0, v[2]))], 0)
    out.set(h1, 6); out.set(h2, 9); out.set(h3, 12); out.set(h4, 15); out.set(h5, 18)
    out.set([chMean, Math.sqrt(Math.max(0, chVar)), satRatio], 21)
    return out
  }

  const stats = new Float32Array(240)
  stats.set(softHist(false), 0)
  stats.set(softHist(true), 64)
  stats.set(zoneMoments(false), 128)
  stats.set(zoneMoments(true), 152)

  // Warm-tone chromaticity & zone Oklab tint stats (16D @ 176)
  let swSum = 0, sCnt = 0
  const warmW = new Float32Array(total)
  for (let i = 0; i < total; i++) {
    const r = lin[i * 3], g = lin[i * 3 + 1], b = lin[i * 3 + 2]
    const sw = Math.max(0, Math.min(1, (r - g) * 4)) * Math.max(0, Math.min(1, (g - b) * 4)) * sal[i]
    warmW[i] = sw
    swSum += sw
    if (sw > 0.05) sCnt++
  }
  if (swSum > 1e-3) {
    const sm = [0, 0, 0], sv = [0, 0, 0]
    let rgR = 0, gbR = 0
    for (let i = 0; i < total; i++) {
      const w = warmW[i] / swSum
      sm[0] += shRgb[i * 3] * w; sm[1] += shRgb[i * 3 + 1] * w; sm[2] += shRgb[i * 3 + 2] * w
      rgR += (lin[i * 3] / Math.max(0.05, lin[i * 3 + 1])) * w
      gbR += (lin[i * 3 + 1] / Math.max(0.05, lin[i * 3 + 2])) * w
    }
    for (let i = 0; i < total; i++) {
      const w = warmW[i] / swSum
      sv[0] += (shRgb[i * 3] - sm[0]) ** 2 * w
      sv[1] += (shRgb[i * 3 + 1] - sm[1]) ** 2 * w
      sv[2] += (shRgb[i * 3 + 2] - sm[2]) ** 2 * w
    }
    stats.set([
      sm[0], sm[1], sm[2], Math.sqrt(Math.max(0, sv[0])), Math.sqrt(Math.max(0, sv[1])), Math.sqrt(Math.max(0, sv[2])),
      sCnt / total, rgR, gbR, sm[0] - sm[1], sm[1] - sm[2], 0, 0, 0, 0, 0,
    ], 176)
  }

  if (featureRev >= 2) {
    let shA = 0, shB = 0, shN = 0, hiA = 0, hiB = 0, hiN = 0, gmSum = 0
    for (let i = 0; i < total; i++) {
      const r = lin[i * 3], g = lin[i * 3 + 1], b = lin[i * 3 + 2]
      const pr = r > 0 ? r : 0, pg = g > 0 ? g : 0, pb = b > 0 ? b : 0
      const l_ = Math.cbrt(Math.max(0, 0.4122214708 * pr + 0.5363325363 * pg + 0.0514459929 * pb))
      const m_ = Math.cbrt(Math.max(0, 0.2119034982 * pr + 0.6806995451 * pg + 0.1073969566 * pb))
      const s_ = Math.cbrt(Math.max(0, 0.0883024619 * pr + 0.2817188376 * pg + 0.6299787005 * pb))
      const okA = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
      const okB = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
      const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
      if (luma < TINT_SHADOW_LUMA) { shA += okA; shB += okB; shN++ }
      if (luma > TINT_HIGH_LUMA) { hiA += okA; hiB += okB; hiN++ }
      gmSum += shRgb[i * 3 + 1] - 0.5 * (shRgb[i * 3] + shRgb[i * 3 + 2])
    }
    stats[187] = shA / Math.max(1, shN)
    stats[188] = shB / Math.max(1, shN)
    stats[189] = hiA / Math.max(1, hiN)
    stats[190] = hiB / Math.max(1, hiN)
    stats[191] = gmSum / total
  }

  // HDR (>1.0) Super-white & deterministic tone threshold stats (16D @ 192)
  let hdrFrac = 0, hdrExcSum = 0, hdrExcMax = 0, gt80 = 0, gt95 = 0
  let lt02 = 0, lt08 = 0, lumSum = 0, gt60 = 0, lt005 = 0
  let maxR = -1e9, maxG = -1e9, maxB = -1e9, mSum = 0, mGt5 = 0
  for (let i = 0; i < total; i++) {
    const r = lin[i * 3], g = lin[i * 3 + 1], b = lin[i * 3 + 2]
    const mx = Math.max(r, g, b)
    if (mx > 1) { hdrFrac++; const ex = mx - 1; hdrExcSum += ex; if (ex > hdrExcMax) hdrExcMax = ex }
    if (mx > 0.8) gt80++; if (mx > 0.95) gt95++
    const l = 0.2126 * r + 0.7152 * g + 0.0722 * b
    if (l < 0.02) lt02++; if (l < 0.08) lt08++; if (l > 0.6) gt60++; if (l < 0.005) lt005++
    lumSum += l
    if (shRgb[i * 3] > maxR) maxR = shRgb[i * 3]
    if (shRgb[i * 3 + 1] > maxG) maxG = shRgb[i * 3 + 1]
    if (shRgb[i * 3 + 2] > maxB) maxB = shRgb[i * 3 + 2]
    mSum += sal[i]; if (sal[i] > 0.5) mGt5++
  }
  const mMean = mSum / total
  let mVar = 0
  for (let i = 0; i < total; i++) mVar += (sal[i] - mMean) ** 2
  stats.set([
    hdrFrac / total, hdrExcSum / total, hdrExcMax, gt80 / total, gt95 / total,
    lt02 / total, lt08 / total, lumSum / total, gt60 / total, lt005 / total,
    maxR, maxG, maxB, mMean, Math.sqrt(mVar / total), mGt5 / total,
  ], 192)

  // 4-ring spatial stats (32D @ 208)
  const edges = [0, 0.18, 0.34, 0.5, 0.8]
  for (let ri = 0; ri < 4; ri++) {
    let cnt = 0
    const m = [0, 0, 0]; let lm = 0
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const d = Math.hypot(x / (N - 1) - 0.5, y / (N - 1) - 0.5)
        if (d >= edges[ri] && d < edges[ri + 1]) {
          const i = y * N + x
          m[0] += shRgb[i * 3]; m[1] += shRgb[i * 3 + 1]; m[2] += shRgb[i * 3 + 2]
          lm += 0.2126 * shRgb[i * 3] + 0.7152 * shRgb[i * 3 + 1] + 0.0722 * shRgb[i * 3 + 2]
          cnt++
        }
      }
    }
    if (cnt === 0) continue
    m[0] /= cnt; m[1] /= cnt; m[2] /= cnt; lm /= cnt
    const s = [0, 0, 0]; let ls = 0
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const d = Math.hypot(x / (N - 1) - 0.5, y / (N - 1) - 0.5)
        if (d >= edges[ri] && d < edges[ri + 1]) {
          const i = y * N + x
          const l = 0.2126 * shRgb[i * 3] + 0.7152 * shRgb[i * 3 + 1] + 0.0722 * shRgb[i * 3 + 2]
          s[0] += (shRgb[i * 3] - m[0]) ** 2; s[1] += (shRgb[i * 3 + 1] - m[1]) ** 2; s[2] += (shRgb[i * 3 + 2] - m[2]) ** 2
          ls += (l - lm) ** 2
        }
      }
    }
    stats.set([
      m[0], m[1], m[2], Math.sqrt(s[0] / cnt), Math.sqrt(s[1] / cnt), Math.sqrt(s[2] / cnt),
      lm, Math.sqrt(ls / cnt),
    ], 208 + ri * 8)
  }

  return { img, stats }
}

function conv2dS2P1Relu(
  x: Float32Array, cIn: number, h: number, w: number,
  wt: Float32Array, b: Float32Array, cOut: number,
): Float32Array {
  const ho = Math.floor((h + 2 - 3) / 2) + 1
  const wo = Math.floor((w + 2 - 3) / 2) + 1
  const out = new Float32Array(cOut * ho * wo)
  for (let oc = 0; oc < cOut; oc++) {
    const bias = b[oc]
    const wOff0 = oc * cIn * 9
    for (let oy = 0; oy < ho; oy++) {
      for (let ox = 0; ox < wo; ox++) {
        let sum = bias
        for (let ic = 0; ic < cIn; ic++) {
          const xBase = ic * h * w
          const wBase = wOff0 + ic * 9
          for (let ky = 0; ky < 3; ky++) {
            const iy = oy * 2 + ky - 1
            if (iy < 0 || iy >= h) continue
            for (let kx = 0; kx < 3; kx++) {
              const ix = ox * 2 + kx - 1
              if (ix < 0 || ix >= w) continue
              sum += x[xBase + iy * w + ix] * wt[wBase + ky * 3 + kx]
            }
          }
        }
        out[(oc * ho + oy) * wo + ox] = sum > 0 ? sum : 0
      }
    }
  }
  return out
}

function linear(x: Float32Array, wt: Float32Array, b: Float32Array, outD: number, inD: number): Float32Array {
  const out = new Float32Array(outD)
  for (let o = 0; o < outD; o++) {
    let s = b[o]
    const base = o * inD
    for (let i = 0; i < inD; i++) s += x[i] * wt[base + i]
    out[o] = s
  }
  return out
}

function silu(x: number): number {
  return x / (1 + Math.exp(-Math.max(-30, Math.min(30, x))))
}

function layerNormAct(x: Float32Array, g: Float32Array, b: Float32Array, useSilu: boolean): Float32Array {
  const n = x.length
  let mean = 0
  for (let i = 0; i < n; i++) mean += x[i]
  mean /= n
  let v = 0
  for (let i = 0; i < n; i++) v += (x[i] - mean) ** 2
  const inv = 1 / Math.sqrt(v / n + LN_EPS)
  const out = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const val = (x[i] - mean) * inv * g[i] + b[i]
    out[i] = useSilu ? silu(val) : (val > 0 ? val : 0)
  }
  return out
}

function monotoneClampLut(lut: Float32Array, n: number): Float32Array {
  const strides = [n * n * 3, n * 3, 3]
  for (let ch = 0; ch < 3; ch++) {
    const st = strides[ch]
    for (let a = 0; a < n; a++) {
      for (let c = 0; c < n; c++) {
        const base = ch === 0 ? (a * n + c) * 3 : (ch === 1 ? (a * n * n + c) * 3 : (a * n + c) * n * 3)
        let run = lut[base + ch]
        for (let k = 1; k < n; k++) {
          const idx = base + k * st + ch
          if (lut[idx] < run) lut[idx] = run
          else run = lut[idx]
        }
      }
    }
  }
  return lut
}

function encodeBranch(model: LoadedModel, img: Float32Array, stats: Float32Array): Float32Array {
  const w = model.weights
  const c1 = conv2dS2P1Relu(img, 4, 64, 64, w.stem_c1_w, w.stem_c1_b, 32)
  const c2 = conv2dS2P1Relu(c1, 32, 32, 32, w.stem_c2_w, w.stem_c2_b, 64)
  const c3 = conv2dS2P1Relu(c2, 64, 16, 16, w.stem_c3_w, w.stem_c3_b, 128)

  const s8 = new Float32Array(64)
  const sBase = 3 * 4096
  for (let oy = 0; oy < 8; oy++) {
    for (let ox = 0; ox < 8; ox++) {
      let s = 0
      for (let dy = 0; dy < 8; dy++) {
        for (let dx = 0; dx < 8; dx++) s += img[sBase + (oy * 8 + dy) * 64 + (ox * 8 + dx)]
      }
      s8[oy * 8 + ox] = s / 64
    }
  }

  let outSum = 1e-4, ctrSum = 1e-4
  for (let i = 0; i < 64; i++) { outSum += 1 - s8[i]; ctrSum += s8[i] }

  const u = new Float32Array(496)
  for (let ch = 0; ch < 128; ch++) {
    let fo = 0, fc = 0
    const base = ch * 64
    for (let i = 0; i < 64; i++) {
      fo += c3[base + i] * (1 - s8[i])
      fc += c3[base + i] * s8[i]
    }
    u[ch] = fo / outSum
    u[128 + ch] = fc / ctrSum
  }
  u.set(stats, 256)
  const z = linear(u, w.enc_fc_w, w.enc_fc_b, 256, 496)
  return layerNormAct(z, w.enc_ln_g, w.enc_ln_b, model.fusionV2)
}

function decodeSpline(model: LoadedModel, raw: Float32Array): Float32Array {
  const out = new Float32Array(3 * SPLINE_KNOTS)
  for (let ch = 0; ch < 3; ch++) {
    const rOff = ch * (SPLINE_SEGMENTS + 2)
    const deltas = new Float32Array(SPLINE_SEGMENTS)
    let total = 0
    for (let i = 0; i < SPLINE_SEGMENTS; i++) {
      const x = raw[rOff + i]
      const sp = x > 20 ? x : Math.log1p(Math.exp(Math.max(-30, Math.min(20, x))))
      deltas[i] = sp + 0.02
      total += deltas[i]
    }
    const lift = model.liftS * Math.tanh(raw[rOff + SPLINE_SEGMENTS])
    const gain = 1 + model.gainS * Math.tanh(raw[rOff + SPLINE_SEGMENTS + 1])
    let acc = 0
    out[ch * SPLINE_KNOTS] = lift
    for (let j = 1; j < SPLINE_KNOTS; j++) {
      acc += deltas[j - 1]
      out[ch * SPLINE_KNOTS + j] = lift + gain * (acc / (total + 1e-6))
    }
  }
  return out
}

function evalTetra3D(lut: Float32Array, n: number, r: number, g: number, b: number): [number, number, number] {
  const mx = n - 1
  const rs = Math.max(0, Math.min(1, r)) * mx
  const gs = Math.max(0, Math.min(1, g)) * mx
  const bs = Math.max(0, Math.min(1, b)) * mx
  const r0 = Math.min(n - 2, Math.floor(rs))
  const g0 = Math.min(n - 2, Math.floor(gs))
  const b0 = Math.min(n - 2, Math.floor(bs))
  const fr = rs - r0, fg = gs - g0, fb = bs - b0
  const sr = n * n * 3, sg = n * 3
  const i000 = r0 * sr + g0 * sg + b0 * 3
  const i100 = i000 + sr, i010 = i000 + sg, i001 = i000 + 3
  const i110 = i100 + sg, i101 = i100 + 3, i011 = i010 + 3, i111 = i110 + 3
  let c1: number, c2: number, f1: number, f2: number, f3: number
  if (fr >= fg) {
    if (fg >= fb) { c1 = i100; c2 = i110; f1 = fr; f2 = fg; f3 = fb }
    else if (fr >= fb) { c1 = i100; c2 = i101; f1 = fr; f2 = fb; f3 = fg }
    else { c1 = i001; c2 = i101; f1 = fb; f2 = fr; f3 = fg }
  } else {
    if (fb > fg) { c1 = i001; c2 = i011; f1 = fb; f2 = fg; f3 = fr }
    else if (fb > fr) { c1 = i010; c2 = i011; f1 = fg; f2 = fb; f3 = fr }
    else { c1 = i010; c2 = i110; f1 = fg; f2 = fr; f3 = fb }
  }
  const w0 = 1 - f1, w1 = f1 - f2, w2 = f2 - f3, w3 = f3
  return [
    w0 * lut[i000] + w1 * lut[c1] + w2 * lut[c2] + w3 * lut[i111],
    w0 * lut[i000 + 1] + w1 * lut[c1 + 1] + w2 * lut[c2 + 1] + w3 * lut[i111 + 1],
    w0 * lut[i000 + 2] + w1 * lut[c1 + 2] + w2 * lut[c2 + 2] + w3 * lut[i111 + 2],
  ]
}

export function resampleLutTetra(lut: ArrayLike<number>, srcSize: number, dstSize: number): Float32Array {
  if (srcSize === dstSize) return Float32Array.from(lut)
  const srcArr = lut instanceof Float32Array ? lut : Float32Array.from(lut)
  const out = new Float32Array(dstSize * dstSize * dstSize * 3)
  const denom = Math.max(1, dstSize - 1)
  let q = 0
  for (let r = 0; r < dstSize; r++) {
    const rn = r / denom
    for (let gg = 0; gg < dstSize; gg++) {
      const gn = gg / denom
      for (let b = 0; b < dstSize; b++) {
        const bn = b / denom
        const [or, og, ob] = evalTetra3D(srcArr, srcSize, rn, gn, bn)
        out[q++] = Math.max(0, Math.min(1, or))
        out[q++] = Math.max(0, Math.min(1, og))
        out[q++] = Math.max(0, Math.min(1, ob))
      }
    }
  }
  return out
}

function composeSrgbAnchor(
  model: LoadedModel,
  spline: Float32Array,
  basisW: Float32Array,
  mat: Float32Array,
  sh: Shaper,
  targetN: number,
): Float32Array {
  const g = model.modelGrid
  const spG = new Float32Array(3 * g)
  for (let ch = 0; ch < 3; ch++) {
    for (let j = 0; j < g; j++) {
      let s = 0
      for (let k = 0; k < SPLINE_KNOTS; k++) s += spline[ch * SPLINE_KNOTS + k] * model.sampleM[k * g + j]
      spG[ch * g + j] = s
    }
  }
  const bank = model.weights.basis_bank
  const total = g * g * g
  const lutSh = new Float32Array(total * 3)
  let p = 0
  for (let r = 0; r < g; r++) {
    const sr = spG[r]
    for (let gg = 0; gg < g; gg++) {
      const sg = spG[g + gg]
      for (let b = 0; b < g; b++) {
        const sb = spG[2 * g + b]
        let o0 = mat[0] * sr + mat[1] * sg + mat[2] * sb
        let o1 = mat[3] * sr + mat[4] * sg + mat[5] * sb
        let o2 = mat[6] * sr + mat[7] * sg + mat[8] * sb
        for (let k = 0; k < model.nBasis; k++) {
          const bk = basisW[k]
          const off = (k * total + p) * 3
          o0 += bk * bank[off]
          o1 += bk * bank[off + 1]
          o2 += bk * bank[off + 2]
        }
        lutSh[p * 3] = o0
        lutSh[p * 3 + 1] = o1
        lutSh[p * 3 + 2] = o2
        p++
      }
    }
  }

  if (model.fusionV2) {
    monotoneClampLut(lutSh, g)
  }

  const out = new Float32Array(targetN * targetN * targetN * 3)
  let q = 0
  for (let r = 0; r < targetN; r++) {
    const sr = sh.forward(srgbToLinVal(r / (targetN - 1)))
    for (let gg = 0; gg < targetN; gg++) {
      const sg = sh.forward(srgbToLinVal(gg / (targetN - 1)))
      for (let b = 0; b < targetN; b++) {
        const sb = sh.forward(srgbToLinVal(b / (targetN - 1)))
        const [or, og, ob] = evalTetra3D(lutSh, g, sr, sg, sb)
        out[q * 3] = linToSrgbVal(sh.inverse(or))
        out[q * 3 + 1] = linToSrgbVal(sh.inverse(og))
        out[q * 3 + 2] = linToSrgbVal(sh.inverse(ob))
        q++
      }
    }
  }
  if (model.fusionV2) {
    monotoneClampLut(out, targetN)
  }
  return out
}

function sig(x: number): number {
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))))
}

export function runFp16Inference(
  model: LoadedModel,
  srcProxy: ImageData,
  refProxy: ImageData,
  targetSize = 17,
): InferOutput {
  const t0 = performance.now()
  const sh = new Shaper(model.manifest.shaper)
  const srcIn = buildProxyAndStats(srcProxy, sh, model.featureRev)
  const refIn = buildProxyAndStats(refProxy, sh, model.featureRev)

  const zSrc = encodeBranch(model, srcIn.img, srcIn.stats)
  const zRef = encodeBranch(model, refIn.img, refIn.stats)

  const joint = new Float32Array(1024)
  for (let i = 0; i < 256; i++) {
    joint[i] = zSrc[i]
    joint[256 + i] = zRef[i]
    joint[512 + i] = zRef[i] - zSrc[i]
    joint[768 + i] = zSrc[i] * zRef[i]
  }
  const w = model.weights
  const h1 = layerNormAct(linear(joint, w.fus_1_w, w.fus_1_b, 384, 1024), w.fus_ln_g, w.fus_ln_b, model.fusionV2)
  const f2 = linear(h1, w.fus_2_w, w.fus_2_b, 256, 384)
  const h = new Float32Array(256)
  if (model.fusionV2) {
    const f2Act = layerNormAct(f2, w.fus_2_ln_g, w.fus_2_ln_b, true)
    const skipW = w.fus_skip_w
    for (let o = 0; o < 256; o++) {
      let skip = 0
      const base = o * 384
      for (let i = 0; i < 384; i++) skip += h1[i] * skipW[base + i]
      h[o] = f2Act[o] + skip
    }
  } else {
    for (let i = 0; i < 256; i++) h[i] = f2[i] > 0 ? f2[i] : 0
  }

  const sp = decodeSpline(model, linear(h, w.head_sp_w, w.head_sp_b, 102, 256))
  const bw = linear(h, w.head_bw_w, w.head_bw_b, model.nBasis, 256).map((v) => model.bwS * Math.tanh(v))
  const mt = linear(h, w.head_mt_w, w.head_mt_b, 9, 256).map((v, i) => (i % 4 === 0 ? 1 : 0) + model.matS * Math.tanh(v))
  const optRaw = linear(zRef, w.head_opt_w, w.head_opt_b, 3, 256)
  const optical: [number, number, number] = [sig(optRaw[0]), sig(optRaw[1]), sig(optRaw[2])]

  const lutTable = composeSrgbAnchor(model, sp, bw, mt, sh, targetSize)

  const spline = [
    Array.from(sp.subarray(0, SPLINE_KNOTS)),
    Array.from(sp.subarray(SPLINE_KNOTS, SPLINE_KNOTS * 2)),
    Array.from(sp.subarray(SPLINE_KNOTS * 2, SPLINE_KNOTS * 3)),
  ]
  return {
    size: targetSize,
    lutTable,
    spline,
    optical,
    inferMs: Number((performance.now() - t0).toFixed(1)),
    synthesizeAtSize: (targetN: 17 | 33 | 65) =>
      targetN === targetSize ? lutTable : composeSrgbAnchor(model, sp, bw, mt, sh, targetN),
  }
}

export function formatCubeText(lut: Float32Array, size: number, title: string, mix = 100): string {
  const lines = [`TITLE "${title}"`, `LUT_3D_SIZE ${size}`, 'DOMAIN_MIN 0.0 0.0 0.0', 'DOMAIN_MAX 1.0 1.0 1.0', '']
  const a = Math.max(0, Math.min(1.5, mix / 100))
  for (let b = 0; b < size; b++) {
    const bn = b / (size - 1)
    for (let g = 0; g < size; g++) {
      const gn = g / (size - 1)
      for (let r = 0; r < size; r++) {
        const rn = r / (size - 1)
        const off = (r * size * size + g * size + b) * 3
        const vr = Math.max(0, Math.min(1, rn + (lut[off] - rn) * a))
        const vg = Math.max(0, Math.min(1, gn + (lut[off + 1] - gn) * a))
        const vb = Math.max(0, Math.min(1, bn + (lut[off + 2] - bn) * a))
        lines.push(`${vr.toFixed(6)} ${vg.toFixed(6)} ${vb.toFixed(6)}`)
      }
    }
  }
  return lines.join('\n') + '\n'
}
