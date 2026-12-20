import { useEffect, useRef } from 'react'

export function SplineCurveCard({
  spline,
  lutTable,
  lutSize,
  mix = 100,
  title,
  width = 236,
  height = 84,
}: {
  spline?: number[][] | null
  lutTable?: ArrayLike<number> | null
  lutSize?: number
  mix?: number
  title?: string
  width?: number
  height?: number
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const cv = canvasRef.current
    if (!cv) return
    const ctx = cv.getContext('2d')
    if (!ctx) return
    const w = cv.width
    const h = cv.height
    ctx.clearRect(0, 0, w, h)

    // Background & grid
    ctx.fillStyle = '#070a12'
    ctx.fillRect(0, 0, w, h)
    ctx.strokeStyle = 'rgba(148,163,184,0.16)'
    ctx.lineWidth = 1
    for (let i = 1; i < 4; i++) {
      const gx = (w * i) / 4
      const gy = (h * i) / 4
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke()
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke()
    }
    // Identity diagonal
    ctx.strokeStyle = 'rgba(148,163,184,0.34)'
    ctx.setLineDash([3, 3])
    ctx.beginPath()
    ctx.moveTo(0, h)
    ctx.lineTo(w, 0)
    ctx.stroke()
    ctx.setLineDash([])

    const a = Math.max(0, Math.min(1.5, mix / 100))
    const colors = ['#f87171', '#4ade80', '#38bdf8']

    if (spline && spline.length === 3 && spline[0].length >= 2) {
      const n = spline[0].length
      for (let ch = 0; ch < 3; ch++) {
        ctx.strokeStyle = colors[ch]
        ctx.lineWidth = 1.65
        ctx.beginPath()
        for (let i = 0; i < n; i++) {
          const xn = i / (n - 1)
          const raw = spline[ch][i] ?? xn
          const yn = Math.max(0, Math.min(1, xn + (raw - xn) * a))
          const px = xn * (w - 4) + 2
          const py = h - 2 - yn * (h - 4)
          if (i === 0) ctx.moveTo(px, py)
          else ctx.lineTo(px, py)
        }
        ctx.stroke()
      }
      return
    }

    if (lutTable && lutSize && lutSize >= 2) {
      const n2 = lutSize * lutSize
      for (let ch = 0; ch < 3; ch++) {
        ctx.strokeStyle = colors[ch]
        ctx.lineWidth = 1.65
        ctx.beginPath()
        for (let i = 0; i < lutSize; i++) {
          const xn = i / (lutSize - 1)
          const raw = lutTable[(i * n2 + i * lutSize + i) * 3 + ch] ?? xn
          const yn = Math.max(0, Math.min(1, xn + (raw - xn) * a))
          const px = xn * (w - 4) + 2
          const py = h - 2 - yn * (h - 4)
          if (i === 0) ctx.moveTo(px, py)
          else ctx.lineTo(px, py)
        }
        ctx.stroke()
      }
    }
  }, [spline, lutTable, lutSize, mix])

  return (
    <div className="iris-spline-wrap">
      {title && <span className="iris-spline-title mono">{title}</span>}
      <canvas ref={canvasRef} width={width} height={height} className="iris-spline-canvas" />
    </div>
  )
}
