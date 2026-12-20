import { useEffect, useRef, useState } from 'react'
import { IrisLogo } from '../components/Logo'
import { LutCube3D } from '../components/LutCube3D'
import { DEFAULT_REF_BY_SCENE, IrisWebglRenderer, renderCpuTetraDithered, SAMPLE_REFS, SAMPLE_SCENES, type SampleRef } from '../gl/webglLut'
import { COPY, type Lang } from '../i18n/copy'

export interface AiShowcaseItem {
  scene_id: 'portrait' | 'street' | 'landscape' | 'illust'
  ref_id: string
  ref_label_en: string
  ref_label_ko: string
  ref_url: string
  model_id: string
  size: number
  optical: [number, number, number]
  spline: number[][]
  lut_table: number[]
}

export default function LandingPage({
  lang,
  theme,
  aiShowcase,
  onToggleLang,
  onToggleTheme,
  onOpenStudio,
}: {
  lang: Lang
  theme: 'light' | 'dark'
  aiShowcase: AiShowcaseItem[]
  onToggleLang: () => void
  onToggleTheme: () => void
  onOpenStudio: () => void
}) {
  const t = COPY[lang]
  const p = t.paper
  const [wipe, setWipe] = useState(52)
  const [activeSceneIdx, setActiveSceneIdx] = useState(0)
  const [activeRefId, setActiveRefId] = useState<SampleRef['id']>(DEFAULT_REF_BY_SCENE[SAMPLE_SCENES[0].id])
  const activeScene = SAMPLE_SCENES[activeSceneIdx] ?? SAMPLE_SCENES[0]
  const activeAi =
    aiShowcase.find((x) => x.scene_id === activeScene.id && x.ref_id === activeRefId) ??
    aiShowcase.find((x) => x.scene_id === activeScene.id) ??
    aiShowcase[0] ??
    null
  const afterCanvasRef = useRef<HTMLCanvasElement>(null)
  const wipeBoxRef = useRef<HTMLDivElement>(null)
  const dragWipeRef = useRef(false)
  const glRef = useRef<IrisWebglRenderer | null>(null)
  const glFailedRef = useRef(false)
  const loadedImgRef = useRef<{ url: string; img: HTMLImageElement } | null>(null)

  useEffect(() => {
    const cv = afterCanvasRef.current
    if (!cv) return
    try {
      glRef.current = new IrisWebglRenderer(cv)
      glFailedRef.current = false
    } catch {
      glRef.current = null
      glFailedRef.current = true
    }
    return () => {
      glRef.current?.dispose()
      glRef.current = null
    }
  }, [])

  useEffect(() => {
    const cv = afterCanvasRef.current
    if (!cv || !activeAi) return

    const drawWith = (img: HTMLImageElement) => {
      if (glRef.current && !glFailedRef.current) {
        try {
          glRef.current.setSource(img)
          glRef.current.setLut(activeAi.lut_table, activeAi.size)
          glRef.current.render({
            mix: 100,
            colorBoost: 100,
            contrast: 100,
            vignette: 0,
            bloom: 0,
            halation: 0,
            interp: 'tetrahedral',
          })
          return
        } catch {
          glFailedRef.current = true
          glRef.current?.dispose()
          glRef.current = null
        }
      }
      const ctx = cv.getContext('2d')
      if (ctx) {
        renderCpuTetraDithered(ctx, img, activeAi.lut_table, activeAi.size, {
          mix: 100,
          colorBoost: 100,
          contrast: 100,
        })
      }
    }

    if (loadedImgRef.current?.url === activeScene.url) {
      drawWith(loadedImgRef.current.img)
      return
    }

    let cancelled = false
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => {
      if (cancelled) return
      loadedImgRef.current = { url: activeScene.url, img }
      drawWith(img)
    }
    img.src = activeScene.url
    return () => {
      cancelled = true
    }
  }, [activeScene.url, activeAi])

  const updateWipeFromClientX = (clientX: number) => {
    const el = wipeBoxRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    if (rect.width <= 0) return
    const pct = ((clientX - rect.left) / rect.width) * 100
    setWipe(Math.max(0, Math.min(100, Math.round(pct * 10) / 10)))
  }

  return (
    <div className="paper-shell">
      <nav className="paper-nav">
        <div className="paper-nav-inner">
          <IrisLogo size={30} />
          <div className="paper-nav-links">
            <button type="button" className="nav-btn primary" onClick={onOpenStudio}>
              {t.nav.studio}
            </button>
            <a className="nav-btn" href="https://github.com/yeongho-je/iris-lut" target="_blank" rel="noreferrer">
              {t.nav.github}
            </a>
            <button type="button" className="nav-btn mono" onClick={onToggleLang}>
              {lang === 'en' ? 'KO' : 'EN'}
            </button>
            <button type="button" className="nav-btn" onClick={onToggleTheme}>
              {theme === 'light' ? t.nav.themeDark : t.nav.themeLight}
            </button>
          </div>
        </div>
      </nav>

      <article className="paper-article">
        <header className="paper-header">
          <div className="paper-eyebrow">{p.eyebrow}</div>
          <h1 className="paper-title">{p.title}</h1>
          <div className="paper-meta">
            <strong>{p.author}</strong>
            <span>·</span>
            <span>{p.role}</span>
            <span>·</span>
            <a href="https://github.com/yeongho-je/iris-lut" target="_blank" rel="noreferrer" className="mono">
              {p.repoLabel}
            </a>
          </div>
          <div className="paper-cta-row">
            <button type="button" className="cta-solid" onClick={onOpenStudio}>
              {p.launchStudio}
            </button>
            <a className="cta-outline" href="https://github.com/yeongho-je/iris-lut" target="_blank" rel="noreferrer">
              {p.viewCode}
            </a>
          </div>
        </header>

        <section className="paper-abstract">
          <h2>{p.abstractTitle}</h2>
          <p>{p.abstractBody}</p>
        </section>

        <section className="paper-section">
          <h2>{p.eqTitle}</h2>
          <div className="eq-grid">
            <div className="eq-card">
              <div className="eq-label">{p.eqShaperLabel}</div>
              <pre className="eq-code">{`S(x) = { slope · x + y₀        , x ≤ 2^(ev_toe)
       { (log₂(x) − ev_min)/Δ  , x > 2^(ev_toe)  (unbounded > 1.0)`}</pre>
            </div>
            <div className="eq-card">
              <div className="eq-label">{p.eqLutLabel}</div>
              <pre className="eq-code">{`L(c) = M₃ₓ₃ · Spline₃₃(S(c)) + Σₖ wₖ · Bₖ(c)
L_mono = MonotoneProject₃₃(L)`}</pre>
            </div>
          </div>
        </section>

        <section className="paper-section">
          <h2>{p.archTitle}</h2>
          <div className="arch-flow">
            {p.archSteps.map((s) => (
              <div key={s.k} className="arch-node">
                <span className="arch-num">{s.k}</span>
                <strong>{s.t}</strong>
                <p>{s.d}</p>
              </div>
            ))}
          </div>
        </section>

        <section className="paper-section">
          <h2>{p.benchTitle}</h2>
          <div className="table-wrap">
            <table className="bench-table">
              <thead>
                <tr>
                  <th>{p.benchCols.model}</th>
                  <th>{p.benchCols.domain}</th>
                  <th>{p.benchCols.shaper}</th>
                  <th>{p.benchCols.baseline}</th>
                  <th>{p.benchCols.holdout}</th>
                  <th>{p.benchCols.mono}</th>
                  <th>{p.benchCols.latency}</th>
                </tr>
              </thead>
              <tbody className="mono">
                <tr>
                  <td><strong>iris-cinema-base</strong></td>
                  <td>Cinema / Photo</td>
                  <td>−12.0 ~ +4.0 EV</td>
                  <td>8.43</td>
                  <td className="hl-ok">3.94</td>
                  <td>0.00%</td>
                  <td>1.05 ms</td>
                </tr>
                <tr>
                  <td><strong>iris-illust-base</strong></td>
                  <td>Illustration</td>
                  <td>−10.0 ~ +2.0 EV</td>
                  <td>7.54</td>
                  <td className="hl-accent">3.64</td>
                  <td>0.00%</td>
                  <td>1.16 ms</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p className="paper-note">{p.benchNote}</p>
        </section>

        <section className="paper-section">
          <h2>{p.demoTitle}</h2>
          <p className="paper-sub">{p.demoSub}</p>
          <div className="demo-grid">
            <div className="demo-wipe-card">
              <div className="demo-scene-pills">
                {SAMPLE_SCENES.map((sc, idx) => (
                  <button
                    key={sc.id}
                    type="button"
                    className={idx === activeSceneIdx ? 'active' : ''}
                    onClick={() => {
                      setActiveSceneIdx(idx)
                      setActiveRefId(DEFAULT_REF_BY_SCENE[sc.id])
                    }}
                  >
                    {lang === 'en' ? sc.labelEn : sc.labelKo}
                  </button>
                ))}
              </div>
              <div
                ref={wipeBoxRef}
                className="demo-wipe"
                onPointerDown={(e) => {
                  dragWipeRef.current = true
                  e.currentTarget.setPointerCapture?.(e.pointerId)
                  updateWipeFromClientX(e.clientX)
                }}
                onPointerMove={(e) => {
                  if (!dragWipeRef.current) return
                  updateWipeFromClientX(e.clientX)
                }}
                onPointerUp={() => {
                  dragWipeRef.current = false
                }}
                onPointerCancel={() => {
                  dragWipeRef.current = false
                }}
              >
                <canvas ref={afterCanvasRef} className="demo-img" />
                <div className="demo-clip" style={{ clipPath: `inset(0 ${100 - wipe}% 0 0)` }}>
                  <img src={activeScene.url} alt={p.wipeBefore} className="demo-img" draggable={false} />
                </div>
                <div className="demo-line" style={{ left: `${wipe}%` }} />
                <span className="demo-tag left">{p.wipeBefore}</span>
                <span className="demo-tag right">{activeAi ? activeAi.model_id : p.wipeAfter}</span>
                {activeAi && (
                  <div className="demo-ref-inset">
                    <img src={activeAi.ref_url} alt={lang === 'en' ? activeAi.ref_label_en : activeAi.ref_label_ko} draggable={false} />
                    <span>{`${p.demoRefBadge}: ${lang === 'en' ? activeAi.ref_label_en : activeAi.ref_label_ko}`}</span>
                  </div>
                )}
              </div>
              <input
                type="range"
                min={0}
                max={100}
                step={0.5}
                value={wipe}
                onChange={(e) => setWipe(Number(e.target.value))}
                className="demo-slider"
                aria-label="Compare before and after"
              />
              <div className="demo-ref-pills">
                {SAMPLE_REFS.map((rf) => (
                  <button
                    key={rf.id}
                    type="button"
                    className={activeRefId === rf.id ? 'active' : ''}
                    onClick={() => setActiveRefId(rf.id)}
                  >
                    <img src={rf.url} alt="" />
                    <span>{lang === 'en' ? rf.labelEn : rf.labelKo}</span>
                  </button>
                ))}
              </div>
              {activeAi && (
                <div className="demo-subnote mono">
                  {`${activeAi.model_id} · 17³ 6-Tetrahedral WebGL2 · ${p.demoRefBadge}: ${lang === 'en' ? activeAi.ref_label_en : activeAi.ref_label_ko}`}
                </div>
              )}
            </div>
            <div className="demo-cube-card">
              <LutCube3D
                lutTable={activeAi?.lut_table ?? null}
                lutSize={activeAi?.size ?? 17}
                mix={100}
                colorBoost={100}
                contrast={100}
                width={290}
                height={240}
                hint={p.cubeHint}
              />
            </div>
          </div>
        </section>

        <section className="paper-section">
          <h2>{p.useCasesTitle}</h2>
          <div className="usecase-grid">
            {p.useCases.map((uc) => (
              <div key={uc.title} className="usecase-card">
                <div className="usecase-metric mono">{uc.metric}</div>
                <h3>{uc.title}</h3>
                <p>{uc.desc}</p>
              </div>
            ))}
          </div>
        </section>

        <section className="paper-section">
          <h2>{p.cliTitle}</h2>
          <pre className="cli-block mono">{`pip install git+https://github.com/yeongho-je/iris-lut.git

# Inspect exposure EV & Oklab balance
iris analyze scene.png

# Predict a 33^3 HDR .cube LUT with FP16 weights
iris bake --source scene.png --ref film_ref.jpg \\
  --weights iris-cinema-base.fp16.npz --domain cinema --size 33 --bit-depth 16i`}</pre>
        </section>

        <footer className="paper-footer">{p.footerNote}</footer>
      </article>
    </div>
  )
}
