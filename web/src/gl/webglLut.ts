export interface ShaderGradeParams {
  mix: number
  vignette: number
  bloom: number
  halation: number
  interp: 'tetrahedral' | 'trilinear'
  colorBoost?: number
  contrast?: number
}

const VERT_SRC = `#version 300 es
precision highp float;
out vec2 v_uv;
void main() {
  vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  v_uv = vec2(pos.x, 1.0 - pos.y);
  gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
`

const FRAG_SRC = `#version 300 es
precision highp float;
precision highp sampler3D;

in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_src;
uniform sampler3D u_lut;

uniform int u_has_lut;
uniform int u_lut_size;
uniform int u_use_tri;

uniform float u_mix;
uniform float u_color_boost;
uniform float u_contrast;
uniform float u_vignette;
uniform float u_bloom;
uniform float u_halation;

vec3 fetchLut(sampler3D tex, int r, int g, int b) {
  return texelFetch(tex, ivec3(b, g, r), 0).rgb;
}

vec3 evalTetra(sampler3D tex, int n, vec3 c) {
  float mx = float(n - 1);
  vec3 sc = clamp(c, 0.0, 1.0) * mx;
  ivec3 i0 = min(ivec3(floor(sc)), ivec3(n - 2));
  vec3 f = sc - vec3(i0);
  int r0 = i0.x, g0 = i0.y, b0 = i0.z;
  int r1 = r0 + 1, g1 = g0 + 1, b1 = b0 + 1;
  vec3 c000 = fetchLut(tex, r0, g0, b0);
  vec3 c111 = fetchLut(tex, r1, g1, b1);
  vec3 c1, c2;
  float f1, f2, f3;
  if (f.r >= f.g) {
    if (f.g >= f.b) { c1 = fetchLut(tex, r1, g0, b0); c2 = fetchLut(tex, r1, g1, b0); f1 = f.r; f2 = f.g; f3 = f.b; }
    else if (f.r >= f.b) { c1 = fetchLut(tex, r1, g0, b0); c2 = fetchLut(tex, r1, g0, b1); f1 = f.r; f2 = f.b; f3 = f.g; }
    else { c1 = fetchLut(tex, r0, g0, b1); c2 = fetchLut(tex, r1, g0, b1); f1 = f.b; f2 = f.r; f3 = f.g; }
  } else {
    if (f.b > f.g) { c1 = fetchLut(tex, r0, g0, b1); c2 = fetchLut(tex, r0, g1, b1); f1 = f.b; f2 = f.g; f3 = f.r; }
    else if (f.b > f.r) { c1 = fetchLut(tex, r0, g1, b0); c2 = fetchLut(tex, r0, g1, b1); f1 = f.g; f2 = f.b; f3 = f.r; }
    else { c1 = fetchLut(tex, r0, g1, b0); c2 = fetchLut(tex, r1, g1, b0); f1 = f.g; f2 = f.r; f3 = f.b; }
  }
  return (1.0 - f1) * c000 + (f1 - f2) * c1 + (f2 - f3) * c2 + f3 * c111;
}

vec3 evalTri(sampler3D tex, int n, vec3 c) {
  float mx = float(n - 1);
  vec3 sc = clamp(c, 0.0, 1.0) * mx;
  ivec3 i0 = min(ivec3(floor(sc)), ivec3(n - 2));
  vec3 f = sc - vec3(i0);
  int r0 = i0.x, g0 = i0.y, b0 = i0.z;
  int r1 = r0 + 1, g1 = g0 + 1, b1 = b0 + 1;
  vec3 c00 = mix(fetchLut(tex, r0, g0, b0), fetchLut(tex, r1, g0, b0), f.r);
  vec3 c10 = mix(fetchLut(tex, r0, g1, b0), fetchLut(tex, r1, g1, b0), f.r);
  vec3 c01 = mix(fetchLut(tex, r0, g0, b1), fetchLut(tex, r1, g0, b1), f.r);
  vec3 c11 = mix(fetchLut(tex, r0, g1, b1), fetchLut(tex, r1, g1, b1), f.r);
  return mix(mix(c00, c10, f.g), mix(c01, c11, f.g), f.b);
}

float ign(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec3 srgbToLin(vec3 c) {
  vec3 x = max(c, vec3(0.0));
  return mix(x / 12.92, pow((x + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), x));
}

vec3 linToSrgb(vec3 c) {
  vec3 x = clamp(c, 0.0, 1.0);
  return mix(x * 12.92, 1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), x));
}

vec3 linToOklab(vec3 c) {
  float l = 0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b;
  float m = 0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b;
  float s = 0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b;
  float l_ = pow(max(l, 0.0), 1.0 / 3.0);
  float m_ = pow(max(m, 0.0), 1.0 / 3.0);
  float s_ = pow(max(s, 0.0), 1.0 / 3.0);
  return vec3(
    0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
    1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
    0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
  );
}

vec3 oklabToLin(vec3 lab) {
  float l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
  float m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
  float s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
  float l = l_ * l_ * l_;
  float m = m_ * m_ * m_;
  float s = s_ * s_ * s_;
  return vec3(
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
  );
}

float softShoulder1(float x) {
  if (x <= 0.0) return 0.0;
  if (x <= 0.85) return x;
  return 0.85 + 0.15 * tanh((x - 0.85) / 0.15);
}

vec3 softClipLin(vec3 c) {
  return vec3(softShoulder1(c.r), softShoulder1(c.g), softShoulder1(c.b));
}

void main() {
  vec3 src = texture(u_src, v_uv).rgb;
  vec3 graded = src;
  if (u_has_lut == 1 && u_lut_size >= 2) {
    graded = u_use_tri == 1 ? evalTri(u_lut, u_lut_size, src) : evalTetra(u_lut, u_lut_size, src);
  }

  vec3 srcLin = srgbToLin(src);
  vec3 grdLin = srgbToLin(graded);
  vec3 srcLab = linToOklab(srcLin);
  vec3 grdLab = linToOklab(grdLin);
  vec3 outLab = vec3(
    srcLab.x + (grdLab.x - srcLab.x) * u_mix,
    srcLab.y + (grdLab.y - srcLab.y) * (u_mix * u_color_boost),
    srcLab.z + (grdLab.z - srcLab.z) * (u_mix * u_color_boost)
  );
  vec3 colLin = max(oklabToLin(outLab), vec3(0.0));
  if (abs(u_contrast - 1.0) > 0.005) {
    vec3 cs = clamp(linToSrgb(softClipLin(colLin)), 1e-5, 1.0 - 1e-5);
    vec3 xp = pow(cs, vec3(u_contrast));
    vec3 xq = pow(vec3(1.0) - cs, vec3(u_contrast));
    colLin = srgbToLin(xp / (xp + xq));
  }

  float linL = dot(colLin, vec3(0.2126, 0.7152, 0.0722));
  if (u_bloom > 0.005 && linL > 0.82) {
    float bAmt = (linL - 0.82) * u_bloom * 0.45;
    colLin += vec3(bAmt, bAmt, bAmt * 0.96);
  }
  if (u_halation > 0.005 && linL > 0.85) {
    float hAmt = (linL - 0.85) * u_halation * 0.55;
    colLin += vec3(hAmt * 1.15, hAmt * 0.28, hAmt * 0.08);
  }
  vec2 d = (v_uv - 0.5) * 2.0;
  if (u_vignette > 0.005) {
    colLin *= max(0.18, 1.0 - u_vignette * 0.58 * dot(d, d) * 0.5);
  }

  vec3 col = linToSrgb(softClipLin(colLin));
  float n1 = ign(gl_FragCoord.xy);
  float n2 = ign(gl_FragCoord.xy + vec2(17.13, 31.71));
  col = clamp(col + (n1 - n2) / 255.0, 0.0, 1.0);
  fragColor = vec4(col, 1.0);
}
`

function compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const s = gl.createShader(type)!
  gl.shaderSource(s, src)
  gl.compileShader(s)
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'Shader error')
  return s
}

function packRgbaF32(table: ArrayLike<number>, n: number): Float32Array {
  const total = n * n * n
  const out = new Float32Array(total * 4)
  for (let i = 0; i < total; i++) {
    out[i * 4] = table[i * 3] ?? 0
    out[i * 4 + 1] = table[i * 3 + 1] ?? 0
    out[i * 4 + 2] = table[i * 3 + 2] ?? 0
    out[i * 4 + 3] = 1
  }
  return out
}

function packRgbaU8(table: ArrayLike<number>, n: number): Uint8Array {
  const total = n * n * n
  const out = new Uint8Array(total * 4)
  for (let i = 0; i < total; i++) {
    out[i * 4] = Math.max(0, Math.min(255, Math.round((table[i * 3] ?? 0) * 255)))
    out[i * 4 + 1] = Math.max(0, Math.min(255, Math.round((table[i * 3 + 1] ?? 0) * 255)))
    out[i * 4 + 2] = Math.max(0, Math.min(255, Math.round((table[i * 3 + 2] ?? 0) * 255)))
    out[i * 4 + 3] = 255
  }
  return out
}

export class IrisWebglRenderer {
  private gl: WebGL2RenderingContext
  private prog: WebGLProgram
  private vao: WebGLVertexArrayObject | null
  private srcTex: WebGLTexture
  private lutTex: WebGLTexture
  private lutSize = 0
  private maxTexSize: number
  private width = 1
  private height = 1
  private u: Record<string, WebGLUniformLocation | null> = {}

  constructor(private canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', { premultipliedAlpha: false, preserveDrawingBuffer: true })
    if (!gl) throw new Error('WebGL2 unsupported')
    this.gl = gl
    this.maxTexSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 4096

    const vs = compile(gl, gl.VERTEX_SHADER, VERT_SRC)
    const fs = compile(gl, gl.FRAGMENT_SHADER, FRAG_SRC)
    const p = gl.createProgram()!
    gl.attachShader(p, vs)
    gl.attachShader(p, fs)
    gl.linkProgram(p)
    gl.deleteShader(vs)
    gl.deleteShader(fs)
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'Link error')
    this.prog = p
    this.vao = gl.createVertexArray()

    this.srcTex = gl.createTexture()!
    gl.bindTexture(gl.TEXTURE_2D, this.srcTex)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)

    this.lutTex = gl.createTexture()!
    gl.bindTexture(gl.TEXTURE_3D, this.lutTex)
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)

    for (const k of ['u_src', 'u_lut', 'u_has_lut', 'u_lut_size', 'u_use_tri', 'u_mix', 'u_color_boost', 'u_contrast', 'u_vignette', 'u_bloom', 'u_halation']) {
      this.u[k] = gl.getUniformLocation(p, k)
    }
  }

  setSource(img: HTMLImageElement): { w: number; h: number } {
    const gl = this.gl
    const sc = Math.min(1, this.maxTexSize / Math.max(img.naturalWidth || 1, img.naturalHeight || 1))
    const w = Math.max(1, Math.round((img.naturalWidth || 640) * sc))
    const h = Math.max(1, Math.round((img.naturalHeight || 400) * sc))
    this.width = w
    this.height = h
    this.canvas.width = w
    this.canvas.height = h
    gl.bindTexture(gl.TEXTURE_2D, this.srcTex)
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img)
    return { w, h }
  }

  setLut(table: ArrayLike<number>, size: number): void {
    const gl = this.gl
    gl.bindTexture(gl.TEXTURE_3D, this.lutTex)
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA32F, size, size, size, 0, gl.RGBA, gl.FLOAT, packRgbaF32(table, size))
    if (gl.getError() !== gl.NO_ERROR) {
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, size, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, packRgbaU8(table, size))
    }
    this.lutSize = size
  }

  render(p: ShaderGradeParams): number {
    const t0 = performance.now()
    const gl = this.gl
    gl.viewport(0, 0, this.width, this.height)
    gl.useProgram(this.prog)
    gl.bindVertexArray(this.vao)

    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.srcTex); gl.uniform1i(this.u.u_src, 0)
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, this.lutTex); gl.uniform1i(this.u.u_lut, 1)

    gl.uniform1i(this.u.u_has_lut, this.lutSize >= 2 ? 1 : 0)
    gl.uniform1i(this.u.u_lut_size, this.lutSize)
    gl.uniform1i(this.u.u_use_tri, p.interp === 'trilinear' ? 1 : 0)
    gl.uniform1f(this.u.u_mix, p.mix / 100)
    gl.uniform1f(this.u.u_color_boost, (p.colorBoost ?? 100) / 100)
    gl.uniform1f(this.u.u_contrast, (p.contrast ?? 100) / 100)
    gl.uniform1f(this.u.u_vignette, p.vignette)
    gl.uniform1f(this.u.u_bloom, p.bloom)
    gl.uniform1f(this.u.u_halation, p.halation)

    gl.drawArrays(gl.TRIANGLES, 0, 3)
    gl.finish()
    return Number((performance.now() - t0).toFixed(1))
  }

  dispose(): void {
    const gl = this.gl
    gl.deleteTexture(this.srcTex)
    gl.deleteTexture(this.lutTex)
    if (this.vao) gl.deleteVertexArray(this.vao)
    gl.deleteProgram(this.prog)
  }
}

export interface SampleScene {
  id: 'portrait' | 'street' | 'landscape' | 'illust'
  labelEn: string
  labelKo: string
  url: string
  domain: 'cinema' | 'illust'
}

export interface SampleRef {
  id: 'harbor_twilight' | 'amber_afternoon' | 'verdant_greenhouse' | 'pastel_rooftop'
  labelEn: string
  labelKo: string
  url: string
  domain: 'cinema' | 'illust'
}

export const SAMPLE_SCENES: SampleScene[] = [
  { id: 'portrait', labelEn: 'Portrait', labelKo: '인물', url: './examples/portrait.jpg', domain: 'cinema' },
  { id: 'street', labelEn: 'Street', labelKo: '야간 거리', url: './examples/street.jpg', domain: 'cinema' },
  { id: 'landscape', labelEn: 'Landscape', labelKo: '풍경', url: './examples/landscape.jpg', domain: 'cinema' },
  { id: 'illust', labelEn: 'Illustration', labelKo: '일러스트', url: './examples/illust.jpg', domain: 'illust' },
]

export const SAMPLE_REFS: SampleRef[] = [
  { id: 'harbor_twilight', labelEn: 'Blue Hour Harbor', labelKo: '블루아워 항구', url: './examples/ref_harbor_twilight.jpg', domain: 'cinema' },
  { id: 'amber_afternoon', labelEn: 'Warm Film Interior', labelKo: '웜 필름 인테리어', url: './examples/ref_amber_afternoon.jpg', domain: 'cinema' },
  { id: 'verdant_greenhouse', labelEn: 'Verdant Conservatory', labelKo: '포레스트 온실', url: './examples/ref_verdant_greenhouse.jpg', domain: 'cinema' },
  { id: 'pastel_rooftop', labelEn: 'Sunset Anime Sky', labelKo: '노을 하늘 애니메', url: './examples/ref_pastel_rooftop.jpg', domain: 'illust' },
]

export const DEFAULT_REF_BY_SCENE: Record<SampleScene['id'], SampleRef['id']> = {
  portrait: 'harbor_twilight',
  street: 'amber_afternoon',
  landscape: 'verdant_greenhouse',
  illust: 'verdant_greenhouse',
}

function fract(x: number): number {
  return x - Math.floor(x)
}

function ignCpu(x: number, y: number): number {
  return fract(52.9829189 * fract(x * 0.06711056 + y * 0.00583715))
}

function evalTetraCpu(
  tbl: ArrayLike<number>,
  n: number,
  r: number,
  g: number,
  b: number,
): [number, number, number] {
  const mx = n - 1
  const rs = Math.max(0, Math.min(1, r)) * mx
  const gs = Math.max(0, Math.min(1, g)) * mx
  const bs = Math.max(0, Math.min(1, b)) * mx
  const r0 = Math.min(n - 2, Math.floor(rs))
  const g0 = Math.min(n - 2, Math.floor(gs))
  const b0 = Math.min(n - 2, Math.floor(bs))
  const fr = rs - r0
  const fg = gs - g0
  const fb = bs - b0
  const r1 = r0 + 1
  const g1 = g0 + 1
  const b1 = b0 + 1
  const n2 = n * n

  const o000 = (r0 * n2 + g0 * n + b0) * 3
  const o111 = (r1 * n2 + g1 * n + b1) * 3
  let o1: number
  let o2: number
  let f1: number
  let f2: number
  let f3: number

  if (fr >= fg) {
    if (fg >= fb) {
      o1 = (r1 * n2 + g0 * n + b0) * 3
      o2 = (r1 * n2 + g1 * n + b0) * 3
      f1 = fr; f2 = fg; f3 = fb
    } else if (fr >= fb) {
      o1 = (r1 * n2 + g0 * n + b0) * 3
      o2 = (r1 * n2 + g0 * n + b1) * 3
      f1 = fr; f2 = fb; f3 = fg
    } else {
      o1 = (r0 * n2 + g0 * n + b1) * 3
      o2 = (r1 * n2 + g0 * n + b1) * 3
      f1 = fb; f2 = fr; f3 = fg
    }
  } else {
    if (fb > fg) {
      o1 = (r0 * n2 + g0 * n + b1) * 3
      o2 = (r0 * n2 + g1 * n + b1) * 3
      f1 = fb; f2 = fg; f3 = fr
    } else if (fb > fr) {
      o1 = (r0 * n2 + g1 * n + b0) * 3
      o2 = (r0 * n2 + g1 * n + b1) * 3
      f1 = fg; f2 = fb; f3 = fr
    } else {
      o1 = (r0 * n2 + g1 * n + b0) * 3
      o2 = (r1 * n2 + g1 * n + b0) * 3
      f1 = fg; f2 = fr; f3 = fb
    }
  }

  const w0 = 1 - f1
  const w1 = f1 - f2
  const w2 = f2 - f3
  const w3 = f3
  return [
    w0 * (tbl[o000] ?? 0) + w1 * (tbl[o1] ?? 0) + w2 * (tbl[o2] ?? 0) + w3 * (tbl[o111] ?? 0),
    w0 * (tbl[o000 + 1] ?? 0) + w1 * (tbl[o1 + 1] ?? 0) + w2 * (tbl[o2 + 1] ?? 0) + w3 * (tbl[o111 + 1] ?? 0),
    w0 * (tbl[o000 + 2] ?? 0) + w1 * (tbl[o1 + 2] ?? 0) + w2 * (tbl[o2 + 2] ?? 0) + w3 * (tbl[o111 + 2] ?? 0),
  ]
}

function srgbToLinCpu(x: number): number {
  const v = x > 0 ? x : 0
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4)
}

function linToSrgbCpu(x: number): number {
  const v = x < 0 ? 0 : x > 1 ? 1 : x
  return v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055
}

function softShoulderCpu(x: number): number {
  if (x <= 0) return 0
  if (x <= 0.85) return x
  return 0.85 + 0.15 * Math.tanh((x - 0.85) / 0.15)
}

export function applyOklabGradeExtrapolate(
  sr: number, sg: number, sb: number,
  gr: number, gg: number, gb: number,
  mix: number, colorBoost: number, contrast: number,
): [number, number, number] {
  const slr = srgbToLinCpu(sr), slg = srgbToLinCpu(sg), slb = srgbToLinCpu(sb)
  const glr = srgbToLinCpu(gr), glg = srgbToLinCpu(gg), glb = srgbToLinCpu(gb)

  const sl_ = Math.cbrt(Math.max(0, 0.4122214708 * slr + 0.5363325363 * slg + 0.0514459929 * slb))
  const sm_ = Math.cbrt(Math.max(0, 0.2119034982 * slr + 0.6806995451 * slg + 0.1073969566 * slb))
  const ss_ = Math.cbrt(Math.max(0, 0.0883024619 * slr + 0.2817188376 * slg + 0.6299787005 * slb))
  const sL = 0.2104542553 * sl_ + 0.7936177850 * sm_ - 0.0040720468 * ss_
  const sA = 1.9779984951 * sl_ - 2.4285922050 * sm_ + 0.4505937099 * ss_
  const sB = 0.0259040371 * sl_ + 0.7827717662 * sm_ - 0.8086757660 * ss_

  const gl_ = Math.cbrt(Math.max(0, 0.4122214708 * glr + 0.5363325363 * glg + 0.0514459929 * glb))
  const gm_ = Math.cbrt(Math.max(0, 0.2119034982 * glr + 0.6806995451 * glg + 0.1073969566 * glb))
  const gs_ = Math.cbrt(Math.max(0, 0.0883024619 * glr + 0.2817188376 * glg + 0.6299787005 * glb))
  const gL = 0.2104542553 * gl_ + 0.7936177850 * gm_ - 0.0040720468 * gs_
  const gA = 1.9779984951 * gl_ - 2.4285922050 * gm_ + 0.4505937099 * gs_
  const gB = 0.0259040371 * gl_ + 0.7827717662 * gm_ - 0.8086757660 * gs_

  const cm = mix * colorBoost
  const oL = sL + (gL - sL) * mix
  const oA = sA + (gA - sA) * cm
  const oB = sB + (gB - sB) * cm

  const ol_ = oL + 0.3963377774 * oA + 0.2158037573 * oB
  const om_ = oL - 0.1055613458 * oA - 0.0638541728 * oB
  const os_ = oL - 0.0894841775 * oA - 1.2914855480 * oB
  const ol = ol_ * ol_ * ol_, om = om_ * om_ * om_, os = os_ * os_ * os_
  let cr = linToSrgbCpu(softShoulderCpu(4.0767416621 * ol - 3.3077115913 * om + 0.2309699292 * os))
  let cg = linToSrgbCpu(softShoulderCpu(-1.2684380046 * ol + 2.6097574011 * om - 0.3413193965 * os))
  let cb = linToSrgbCpu(softShoulderCpu(-0.0041960863 * ol - 0.7034186147 * om + 1.7076147010 * os))

  if (Math.abs(contrast - 1) > 0.005) {
    const sc = (v: number) => {
      const xs = Math.max(1e-5, Math.min(1 - 1e-5, v))
      const xp = Math.pow(xs, contrast)
      const xq = Math.pow(1 - xs, contrast)
      return xp / (xp + xq)
    }
    cr = sc(cr); cg = sc(cg); cb = sc(cb)
  }
  return [cr, cg, cb]
}

export function renderCpuTetraDithered(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  lutTable: ArrayLike<number>,
  size: number,
  opts?: { mix?: number; colorBoost?: number; contrast?: number },
): void {
  const w = img.naturalWidth || 640
  const h = img.naturalHeight || 360
  ctx.canvas.width = w
  ctx.canvas.height = h
  ctx.drawImage(img, 0, 0, w, h)
  const imgData = ctx.getImageData(0, 0, w, h)
  const d = imgData.data
  const mix = (opts?.mix ?? 100) / 100
  const colorBoost = (opts?.colorBoost ?? 100) / 100
  const contrast = (opts?.contrast ?? 100) / 100
  const inv255 = 1 / 255
  let i = 0
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const sr = d[i] * inv255
      const sg = d[i + 1] * inv255
      const sb = d[i + 2] * inv255
      const [gr, gg, gb] = evalTetraCpu(lutTable, size, sr, sg, sb)
      const [cr, cg, cb] = applyOklabGradeExtrapolate(sr, sg, sb, gr, gg, gb, mix, colorBoost, contrast)
      const dither = (ignCpu(x + 0.5, y + 0.5) - ignCpu(x + 17.63, y + 32.21)) * inv255
      d[i] = Math.round(Math.max(0, Math.min(1, cr + dither)) * 255)
      d[i + 1] = Math.round(Math.max(0, Math.min(1, cg + dither)) * 255)
      d[i + 2] = Math.round(Math.max(0, Math.min(1, cb + dither)) * 255)
      i += 4
    }
  }
  ctx.putImageData(imgData, 0, 0)
}
