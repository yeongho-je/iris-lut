import { useEffect, useRef, useState } from 'react'
import { applyOklabGradeExtrapolate } from '../gl/webglLut'

export function LutCube3D({
  lutTable,
  lutSize,
  mix = 100,
  colorBoost = 100,
  contrast = 100,
  width = 240,
  height = 176,
  hint,
}: {
  lutTable: number[] | Float32Array | null
  lutSize: number
  mix?: number
  colorBoost?: number
  contrast?: number
  width?: number
  height?: number
  hint?: string
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [angles, setAngles] = useState({ yaw: 0.68, pitch: 0.44 })
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 })

  useEffect(() => {
    const cv = canvasRef.current
    if (!cv) return
    const ctx = cv.getContext('2d')
    if (!ctx) return
    const w = cv.width
    const h = cv.height
    ctx.clearRect(0, 0, w, h)

    const cy = Math.cos(angles.yaw)
    const sy = Math.sin(angles.yaw)
    const cp = Math.cos(angles.pitch)
    const sp = Math.sin(angles.pitch)
    const scale = Math.min(w, h) * 0.60

    const proj = (x: number, y: number, z: number): [number, number, number] => {
      const px = x - 0.5
      const py = y - 0.5
      const pz = z - 0.5
      const rx = px * cy - pz * sy
      const rz = px * sy + pz * cy
      const ry = py * cp - rz * sp
      const fz = py * sp + rz * cp
      return [w / 2 + rx * scale, h / 2 - ry * scale, fz]
    }

    const sample = (rn: number, gn: number, bn: number): [number, number, number] => {
      if (!lutTable || lutSize < 2) return [rn, gn, bn]
      const mx = lutSize - 1
      const rs = Math.max(0, Math.min(1, rn)) * mx
      const gs = Math.max(0, Math.min(1, gn)) * mx
      const bs = Math.max(0, Math.min(1, bn)) * mx
      const r0 = Math.min(lutSize - 2, Math.floor(rs))
      const g0 = Math.min(lutSize - 2, Math.floor(gs))
      const b0 = Math.min(lutSize - 2, Math.floor(bs))
      const fr = rs - r0
      const fg = gs - g0
      const fb = bs - b0
      const n2 = lutSize * lutSize
      const tap = (ri: number, gi: number, bi: number, ch: number) =>
        lutTable[(ri * n2 + gi * lutSize + bi) * 3 + ch] ?? (ch === 0 ? rn : ch === 1 ? gn : bn)
      const tri = (ch: number) => {
        const c00 = tap(r0, g0, b0, ch) * (1 - fr) + tap(r0 + 1, g0, b0, ch) * fr
        const c10 = tap(r0, g0 + 1, b0, ch) * (1 - fr) + tap(r0 + 1, g0 + 1, b0, ch) * fr
        const c01 = tap(r0, g0, b0 + 1, ch) * (1 - fr) + tap(r0 + 1, g0, b0 + 1, ch) * fr
        const c11 = tap(r0, g0 + 1, b0 + 1, ch) * (1 - fr) + tap(r0 + 1, g0 + 1, b0 + 1, ch) * fr
        return (c00 * (1 - fg) + c10 * fg) * (1 - fb) + (c01 * (1 - fg) + c11 * fg) * fb
      }
      const a = Math.max(0, Math.min(2.5, mix / 100))
      const cb = Math.max(0.5, Math.min(3.0, colorBoost / 100))
      const ct = Math.max(0.8, Math.min(1.6, contrast / 100))
      return applyOklabGradeExtrapolate(rn, gn, bn, tri(0), tri(1), tri(2), a, cb, ct)
    }

    const N = 4
    const pts: { sx: number; sy: number; z: number; rn: number; gn: number; bn: number }[] = []
    for (let r = 0; r <= N; r++) {
      for (let g = 0; g <= N; g++) {
        for (let b = 0; b <= N; b++) {
          const rn = r / N
          const gn = g / N
          const bn = b / N
          const [wr, wg, wb] = sample(rn, gn, bn)
          const [sx, sy2, z] = proj(wr, wg, wb)
          pts.push({ sx, sy: sy2, z, rn, gn, bn })
        }
      }
    }

    // Draw outer identity reference cage
    ctx.strokeStyle = 'rgba(148,163,184,0.22)'
    ctx.lineWidth = 1
    const c = (r: number, g: number, b: number) => proj(r, g, b)
    const cage: [[number, number, number], [number, number, number]][] = [
      [[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]], [[0, 0, 1], [1, 0, 1]], [[0, 1, 1], [1, 1, 1]],
      [[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]], [[0, 0, 1], [0, 1, 1]], [[1, 0, 1], [1, 1, 1]],
      [[0, 0, 0], [0, 0, 1]], [[1, 0, 0], [1, 0, 1]], [[0, 1, 0], [0, 1, 1]], [[1, 1, 0], [1, 1, 1]],
    ]
    cage.forEach(([a, b]) => {
      const p1 = c(a[0], a[1], a[2])
      const p2 = c(b[0], b[1], b[2])
      ctx.beginPath()
      ctx.moveTo(p1[0], p1[1])
      ctx.lineTo(p2[0], p2[1])
      ctx.stroke()
    })

    // Draw warped lattice points
    const idx = (r: number, g: number, b: number) => r * (N + 1) * (N + 1) + g * (N + 1) + b
    ctx.strokeStyle = 'rgba(56,189,248,0.26)'
    ctx.lineWidth = 0.9
    for (let i = 0; i <= N; i++) {
      for (let j = 0; j <= N; j++) {
        if (i !== 0 && i !== N && j !== 0 && j !== N) continue
        const pPairs = [
          [idx(0, i, j), idx(N, i, j)],
          [idx(i, 0, j), idx(i, N, j)],
          [idx(i, j, 0), idx(i, j, N)],
        ]
        for (const [pA, pB] of pPairs) {
          ctx.beginPath()
          ctx.moveTo(pts[pA].sx, pts[pA].sy)
          ctx.lineTo(pts[pB].sx, pts[pB].sy)
          ctx.stroke()
        }
      }
    }

    pts.sort((a, b) => a.z - b.z)
    for (const p of pts) {
      ctx.fillStyle = `rgb(${Math.round(p.rn * 255)},${Math.round(p.gn * 255)},${Math.round(p.bn * 255)})`
      ctx.beginPath()
      ctx.arc(p.sx, p.sy, 2.2 + (p.z + 0.9) * 1.15, 0, Math.PI * 2)
      ctx.fill()
    }
  }, [lutTable, lutSize, mix, colorBoost, contrast, angles])

  return (
    <div className="iris-cube-wrap">
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        className="iris-cube-canvas"
        onPointerDown={(e) => {
          dragRef.current = { active: true, x: e.clientX, y: e.clientY }
          ;(e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId)
        }}
        onPointerMove={(e) => {
          if (!dragRef.current.active) return
          const dx = e.clientX - dragRef.current.x
          const dy = e.clientY - dragRef.current.y
          dragRef.current.x = e.clientX
          dragRef.current.y = e.clientY
          setAngles((prev) => ({ yaw: prev.yaw + dx * 0.014, pitch: Math.max(-1.2, Math.min(1.2, prev.pitch + dy * 0.014)) }))
        }}
        onPointerUp={() => {
          dragRef.current.active = false
        }}
      />
      {hint && <span className="iris-cube-hint">{hint}</span>}
    </div>
  )
}
