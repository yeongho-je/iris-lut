import { useEffect, useState } from 'react'
import type { Lang } from './i18n/copy'
import LandingPage, { type AiShowcaseItem } from './pages/LandingPage'
import StudioPage from './pages/StudioPage'

export default function App() {
  const [route, setRoute] = useState<'paper' | 'studio'>(() =>
    window.location.hash === '#/studio' ? 'studio' : 'paper',
  )
  const [lang, setLang] = useState<Lang>('en')
  const [theme, setTheme] = useState<'light' | 'dark'>('light')
  const [aiShowcase, setAiShowcase] = useState<AiShowcaseItem[]>([])

  useEffect(() => {
    const onHash = () => setRoute(window.location.hash === '#/studio' ? 'studio' : 'paper')
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  useEffect(() => {
    document.documentElement.dataset.theme = route === 'studio' ? 'dark' : theme
  }, [theme, route])

  useEffect(() => {
    void fetch('./presets/ai_showcase_luts.json')
      .then((r) => r.json())
      .then((d: { items?: AiShowcaseItem[] }) => setAiShowcase(d.items ?? []))
      .catch(() => undefined)
  }, [])

  const openStudio = () => {
    window.location.hash = '#/studio'
    setRoute('studio')
  }
  const openPaper = () => {
    window.location.hash = '#/'
    setRoute('paper')
  }

  if (route === 'studio') {
    return (
      <StudioPage
        lang={lang}
        aiShowcase={aiShowcase}
        onToggleLang={() => setLang((l) => (l === 'en' ? 'ko' : 'en'))}
        onBackPaper={openPaper}
      />
    )
  }

  return (
    <LandingPage
      lang={lang}
      theme={theme}
      aiShowcase={aiShowcase}
      onToggleLang={() => setLang((l) => (l === 'en' ? 'ko' : 'en'))}
      onToggleTheme={() => setTheme((th) => (th === 'light' ? 'dark' : 'light'))}
      onOpenStudio={openStudio}
    />
  )
}
