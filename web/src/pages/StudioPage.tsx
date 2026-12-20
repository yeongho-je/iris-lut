import { useEffect, useRef, useState, type ChangeEvent } from 'react'
import { IrisLogo } from '../components/Logo'
import { LutCube3D } from '../components/LutCube3D'
import { SplineCurveCard } from '../components/SplineCurveCard'
import { formatCubeText, loadFp16Model, resampleLutTetra, runFp16Inference, type LoadedModel } from '../engine/fp16Inference'
import { DEFAULT_REF_BY_SCENE, IrisWebglRenderer, SAMPLE_REFS, SAMPLE_SCENES } from '../gl/webglLut'
import { COPY, type Lang } from '../i18n/copy'
import type { AiShowcaseItem } from './LandingPage'

function downloadFile(name: string, text: string): void {
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = name
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(url)
}

function imageToProxyData(url: string, maxDim = 640): Promise<ImageData> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => {
      const iw = img.naturalWidth || maxDim
      const ih = img.naturalHeight || maxDim
      const scale = Math.min(1, maxDim / Math.max(iw, ih))
      const w = Math.max(64, Math.round(iw * scale))
      const h = Math.max(64, Math.round(ih * scale))
      const c = document.createElement('canvas')
      c.width = w
      c.height = h
      const ctx = c.getContext('2d')!
      ctx.drawImage(img, 0, 0, w, h)
      resolve(ctx.getImageData(0, 0, w, h))
    }
    img.onerror = () => reject(new Error('Image load failed'))
    img.src = url
  })
}

export default function StudioPage({
  lang,
  aiShowcase,
  onToggleLang,
  onBackPaper,
}: {
  lang: Lang
  aiShowcase: AiShowcaseItem[]
  onToggleLang: () => void
  onBackPaper: () => void
}) {
  const t = COPY[lang]
  const s = t.studio
  const [sampleIdx, setSampleIdx] = useState(0)
  const [srcUrl, setSrcUrl] = useState(() => SAMPLE_SCENES[0].url)
  const [refUrl, setRefUrl] = useState<string>(() => SAMPLE_REFS[0].url)
  const [domain, setDomain] = useState<'cinema' | 'illust'>('cinema')
  const [hudOpen, setHudOpen] = useState(true)

  const [mix, setMix] = useState(100)
  const [colorBoost, setColorBoost] = useState(100)
  const [contrast, setContrast] = useState(100)
  const [vignette, setVignette] = useState(0)
  const [bloom, setBloom] = useState(0)
  const [halation, setHalation] = useState(0)
  const [interp, setInterp] = useState<'tetrahedral' | 'trilinear'>('tetrahedral')
  const [wipe, setWipe] = useState(100)
  const [exportSpec, setExportSpec] = useState<17 | 33 | 65>(33)

  const [models, setModels] = useState<Partial<Record<'cinema' | 'illust', LoadedModel>>>({})
  const [modelPct, setModelPct] = useState<number | null>(null)
  const [statusMsg, setStatusMsg] = useState<string>('')
  const [activeLut, setActiveLut] = useState<{
    table: Float32Array
    size: number
    label: string
    spline?: number[][] | null
    synthesizeAtSize?: (targetN: 17 | 33 | 65) => Float32Array
  } | null>(null)
  const [renderMeta, setRenderMeta] = useState<{ w: number; h: number; ms: number }>({ w: 1280, h: 720, ms: 0 })

  const canvasRef = useRef<HTMLCanvasElement>(null)
  const glRef = useRef<IrisWebglRenderer | null>(null)
  const srcFileRef = useRef<HTMLInputElement>(null)
  const refFileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return
      if (e.key.toLowerCase() === 'h') setHudOpen((v) => !v)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  useEffect(() => {
    if (!canvasRef.current) return
    try {
      const r = new IrisWebglRenderer(canvasRef.current)
      glRef.current = r
      return () => {
        r.dispose()
        glRef.current = null
      }
    } catch {
      glRef.current = null
    }
  }, [])

  // Seed initial view immediately from precomputed neural showcase cache
  useEffect(() => {
    if (activeLut || aiShowcase.length === 0) return
    const sc = SAMPLE_SCENES[0]
    const defRef = DEFAULT_REF_BY_SCENE[sc.id]
    const cached = aiShowcase.find((x) => x.scene_id === sc.id && x.ref_id === defRef) ?? aiShowcase[0]
    if (!cached) return
    const arr = Float32Array.from(cached.lut_table)
    setActiveLut({
      table: arr,
      size: cached.size,
      label: cached.model_id,
      spline: cached.spline,
      synthesizeAtSize: (targetN) => resampleLutTetra(arr, cached.size, targetN),
    })
    setStatusMsg(`${cached.model_id} · FP16`)
  }, [aiShowcase, activeLut])

  // Upload source image to GPU at native 1:1 resolution
  useEffect(() => {
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => {
      if (glRef.current) {
        const sz = glRef.current.setSource(img)
        setRenderMeta((prev) => ({ ...prev, w: sz.w, h: sz.h }))
        if (activeLut) {
          glRef.current.setLut(activeLut.table, activeLut.size)
          const ms = glRef.current.render({ mix, colorBoost, contrast, vignette, bloom, halation, interp })
          setRenderMeta((prev) => ({ ...prev, ms }))
        }
      }
    }
    img.src = srcUrl
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [srcUrl])

  // Upload LUT & render on GPU whenever parameters change
  useEffect(() => {
    if (!glRef.current || !activeLut) return
    glRef.current.setLut(activeLut.table, activeLut.size)
    const ms = glRef.current.render({ mix, colorBoost, contrast, vignette, bloom, halation, interp })
    setRenderMeta((prev) => ({ ...prev, ms }))
  }, [activeLut, mix, colorBoost, contrast, vignette, bloom, halation, interp])

  const runLiveAiMatch = async (
    targetSrcUrl: string,
    nextRefUrl: string,
    targetDomain: 'cinema' | 'illust',
  ) => {
    try {
      let model = models[targetDomain]
      if (!model) {
        setModelPct(0)
        setStatusMsg(s.modelLoading.replace('{pct}', '0'))
        const path = targetDomain === 'cinema' ? './models/iris-cinema-base.json' : './models/iris-illust-base.json'
        model = await loadFp16Model(path, (pct) => {
          setModelPct(pct)
          setStatusMsg(s.modelLoading.replace('{pct}', String(pct)))
        })
        setModels((prev) => ({ ...prev, [targetDomain]: model }))
        setModelPct(null)
      }
      setStatusMsg(s.inferRunning)
      const [srcProxy, refProxy] = await Promise.all([imageToProxyData(targetSrcUrl, 640), imageToProxyData(nextRefUrl, 640)])
      const out = runFp16Inference(model, srcProxy, refProxy, 17)
      setActiveLut({
        table: out.lutTable,
        size: out.size,
        label: targetDomain === 'cinema' ? 'iris-cinema-base' : 'iris-illust-base',
        spline: out.spline,
        synthesizeAtSize: out.synthesizeAtSize,
      })
      setVignette(0)
      setBloom(0)
      setHalation(0)
      setStatusMsg(s.modelReady.replace('{ms}', String(out.inferMs)))
    } catch (e) {
      setModelPct(null)
      const matchedScene = SAMPLE_SCENES.find((sc) => sc.url === targetSrcUrl)
      const matchedRef = SAMPLE_REFS.find((rf) => rf.url === nextRefUrl)
      const cached =
        matchedScene && matchedRef
          ? aiShowcase.find((x) => x.scene_id === matchedScene.id && x.ref_id === matchedRef.id)
          : undefined
      if (cached) {
        const arr = Float32Array.from(cached.lut_table)
        setActiveLut({
          table: arr,
          size: cached.size,
          label: cached.model_id,
          spline: cached.spline,
          synthesizeAtSize: (targetN) => resampleLutTetra(arr, cached.size, targetN),
        })
        setVignette(0)
        setBloom(0)
        setHalation(0)
        setStatusMsg(`${cached.model_id} · precomputed FP16`)
        return
      }
      setStatusMsg(String(e))
    }
  }

  const handleFile = (ev: ChangeEvent<HTMLInputElement>, target: 'src' | 'ref') => {
    const file = ev.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      const url = String(reader.result || '')
      if (target === 'src') {
        setSrcUrl(url)
        void runLiveAiMatch(url, refUrl, domain)
      } else {
        setRefUrl(url)
        void runLiveAiMatch(srcUrl, url, domain)
      }
    }
    reader.readAsDataURL(file)
    ev.target.value = ''
  }

  const handleExportCube = () => {
    if (!activeLut) return
    const title = `IRIS_${activeLut.label.replace(/[^A-Za-z0-9]+/g, '_')}`
    const exportTbl = activeLut.synthesizeAtSize
      ? activeLut.synthesizeAtSize(exportSpec)
      : resampleLutTetra(activeLut.table, activeLut.size, exportSpec)
    const txt = formatCubeText(exportTbl, exportSpec, title, mix)
    downloadFile(`${title}_${exportSpec}.cube`, txt)
  }

  const handleSavePng = () => {
    if (!canvasRef.current) return
    const a = document.createElement('a')
    a.download = `IRIS_graded_${Date.now()}.png`
    a.href = canvasRef.current.toDataURL('image/png')
    a.click()
  }

  return (
    <div className="studio-viewport">
      <div className="studio-canvas-wrap">
        <canvas ref={canvasRef} className="studio-canvas" />
        {wipe < 100 && (
          <div className="studio-before-clip" style={{ clipPath: `inset(0 ${100 - wipe}% 0 0)` }}>
            <img src={srcUrl} alt={s.wipeBefore} className="studio-canvas" />
          </div>
        )}
        {wipe < 100 && <div className="studio-wipe-bar" style={{ left: `${wipe}%` }} />}
      </div>

      <div className="hud-pill hud-top-left">
        <button type="button" className="hud-icon-btn" onClick={onBackPaper} title={s.backPaper}>
          <IrisLogo size={22} showText={false} />
          <span>{s.backPaper}</span>
        </button>
        <span className="hud-sep" />
        <button type="button" className="hud-btn" onClick={() => srcFileRef.current?.click()}>{s.sourceBtn}</button>
        <button type="button" className="hud-btn accent" onClick={() => refFileRef.current?.click()}>{s.refBtn}</button>
        <button
          type="button"
          className="hud-btn"
          onClick={() => {
            const nextIdx = (sampleIdx + 1) % SAMPLE_SCENES.length
            const sc = SAMPLE_SCENES[nextIdx]
            setSampleIdx(nextIdx)
            setDomain(sc.domain)
            setSrcUrl(sc.url)
            const isBuiltinRef = SAMPLE_REFS.some((r) => r.url === refUrl)
            const nextRefId = DEFAULT_REF_BY_SCENE[sc.id]
            const nextRef = isBuiltinRef ? SAMPLE_REFS.find((r) => r.id === nextRefId) ?? SAMPLE_REFS[0] : null
            const useRefUrl = nextRef ? nextRef.url : refUrl
            if (nextRef) setRefUrl(nextRef.url)
            void runLiveAiMatch(sc.url, useRefUrl, sc.domain)
          }}
        >
          {`${s.sampleBtn}: ${lang === 'en' ? SAMPLE_SCENES[sampleIdx].labelEn : SAMPLE_SCENES[sampleIdx].labelKo}`}
        </button>
        <span className="hud-privacy">● {s.privacy}</span>
        <button type="button" className="hud-btn mono" onClick={onToggleLang}>{lang === 'en' ? 'KO' : 'EN'}</button>
        <input ref={srcFileRef} type="file" accept="image/*" hidden onChange={(e) => handleFile(e, 'src')} />
        <input ref={refFileRef} type="file" accept="image/*" hidden onChange={(e) => handleFile(e, 'ref')} />
      </div>

      <div className={`hud-right ${hudOpen ? '' : 'collapsed'}`}>
        <div className="hud-head">
          <div className="hud-title-row">
            <strong>{s.hudTitle}</strong>
            <span className="mono hud-res">{`${renderMeta.w}×${renderMeta.h} · ${renderMeta.ms} ms`}</span>
          </div>
          <button type="button" className="hud-btn mono" onClick={() => setHudOpen((v) => !v)}>
            {s.hudHideHint}
          </button>
        </div>

        {hudOpen && (
          <div className="hud-body">
            <div className="hud-seg">
              <button
                type="button"
                className={domain === 'cinema' ? 'active' : ''}
                onClick={() => {
                  setDomain('cinema')
                  void runLiveAiMatch(srcUrl, refUrl, 'cinema')
                }}
              >
                {s.domainCinema}
              </button>
              <button
                type="button"
                className={domain === 'illust' ? 'active' : ''}
                onClick={() => {
                  setDomain('illust')
                  void runLiveAiMatch(srcUrl, refUrl, 'illust')
                }}
              >
                {s.domainIllust}
              </button>
            </div>

            <div className="hud-ref-head">
              <span>{s.refPresets}</span>
              <button type="button" className="hud-mini-btn" onClick={() => refFileRef.current?.click()}>
                {s.uploadRef}
              </button>
            </div>
            <div className="hud-ref-grid">
              {SAMPLE_REFS.map((rf) => (
                <button
                  key={rf.id}
                  type="button"
                  className={`hud-ref-thumb ${refUrl === rf.url ? 'active' : ''}`}
                  onClick={() => {
                    setDomain(rf.domain)
                    setRefUrl(rf.url)
                    void runLiveAiMatch(srcUrl, rf.url, rf.domain)
                  }}
                  title={lang === 'en' ? rf.labelEn : rf.labelKo}
                >
                  <img src={rf.url} alt={lang === 'en' ? rf.labelEn : rf.labelKo} />
                  <span>{lang === 'en' ? rf.labelEn : rf.labelKo}</span>
                </button>
              ))}
            </div>

            {(statusMsg || modelPct !== null) && (
              <div className="hud-status mono">{statusMsg}</div>
            )}

            <LutCube3D
              lutTable={activeLut?.table ?? null}
              lutSize={activeLut?.size ?? 17}
              mix={mix}
              colorBoost={colorBoost}
              contrast={contrast}
              width={236}
              height={146}
            />
            <SplineCurveCard
              spline={activeLut?.spline}
              lutTable={activeLut?.table ?? null}
              lutSize={activeLut?.size ?? 17}
              mix={mix}
              title={s.splineTitle}
              width={236}
              height={78}
            />

            <label className="hud-slider">
              <span>{s.mix} <strong className="mono">{mix}%</strong></span>
              <input type="range" min={0} max={250} step={5} value={mix} onChange={(e) => setMix(Number(e.target.value))} />
            </label>
            <label className="hud-slider">
              <span>{s.colorBoost} <strong className="mono">{colorBoost}%</strong></span>
              <input type="range" min={50} max={300} step={5} value={colorBoost} onChange={(e) => setColorBoost(Number(e.target.value))} />
            </label>
            <label className="hud-slider">
              <span>{s.contrast} <strong className="mono">{contrast}%</strong></span>
              <input type="range" min={80} max={160} step={2} value={contrast} onChange={(e) => setContrast(Number(e.target.value))} />
            </label>
            <label className="hud-slider">
              <span>{s.vignette} <strong className="mono">{vignette.toFixed(2)}</strong></span>
              <input type="range" min={0} max={1} step={0.01} value={vignette} onChange={(e) => setVignette(Number(e.target.value))} />
            </label>
            <label className="hud-slider">
              <span>{s.bloom} <strong className="mono">{bloom.toFixed(2)}</strong></span>
              <input type="range" min={0} max={1.5} step={0.01} value={bloom} onChange={(e) => setBloom(Number(e.target.value))} />
            </label>
            <label className="hud-slider">
              <span>{s.halation} <strong className="mono">{halation.toFixed(2)}</strong></span>
              <input type="range" min={0} max={1.5} step={0.01} value={halation} onChange={(e) => setHalation(Number(e.target.value))} />
            </label>
            <label className="hud-slider">
              <span>{s.wipeBefore} / {s.wipeAfter} <strong className="mono">{wipe}%</strong></span>
              <input type="range" min={0} max={100} value={wipe} onChange={(e) => setWipe(Number(e.target.value))} />
            </label>

            <div className="hud-row">
              <button type="button" className={`hud-btn ${interp === 'tetrahedral' ? 'active' : ''}`} onClick={() => setInterp(interp === 'tetrahedral' ? 'trilinear' : 'tetrahedral')}>
                {interp === 'tetrahedral' ? s.tetra : s.tri}
              </button>
            </div>

            <div className="hud-row">
              <select className="hud-select mono" value={exportSpec} onChange={(e) => setExportSpec(Number(e.target.value) as 17 | 33 | 65)}>
                <option value={17}>17³ (8-bit)</option>
                <option value={33}>33³ (16-bit)</option>
                <option value={65}>65³ (32-bit)</option>
              </select>
              <button type="button" className="hud-btn accent" onClick={handleExportCube}>{s.exportCube}</button>
            </div>
            <button type="button" className="hud-btn full" onClick={handleSavePng}>{s.exportPng}</button>
          </div>
        )}
      </div>
    </div>
  )
}
