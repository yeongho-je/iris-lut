export function IrisLogo({ size = 32, showText = true }: { size?: number; showText?: boolean }) {
  return (
    <span className="iris-logo-lockup">
      <svg viewBox="0 0 80 80" width={size} height={size} fill="none" aria-hidden="true">
        <circle cx="40" cy="40" r="34" fill="#0A0D14" stroke="#334155" strokeWidth="2.4" />
        <circle cx="40" cy="40" r="24" stroke="#64748B" strokeWidth="1.2" strokeDasharray="2.5 3.2" />
        <circle cx="40" cy="40" r="14" stroke="#38BDF8" strokeWidth="2.6" />
        <circle cx="40" cy="40" r="6.5" fill="#F8FAFC" />
        <circle cx="43.5" cy="36.5" r="2" fill="#0A0D14" />
        <line x1="64" y1="40" x2="72" y2="40" stroke="#FF5E62" strokeWidth="3.5" strokeLinecap="round" />
        <line x1="52" y1="60.8" x2="56" y2="67.7" stroke="#FBBF24" strokeWidth="3.5" strokeLinecap="round" />
        <line x1="28" y1="60.8" x2="24" y2="67.7" stroke="#34D399" strokeWidth="3.5" strokeLinecap="round" />
        <line x1="16" y1="40" x2="8" y2="40" stroke="#22D3EE" strokeWidth="3.5" strokeLinecap="round" />
        <line x1="28" y1="19.2" x2="24" y2="12.3" stroke="#60A5FA" strokeWidth="3.5" strokeLinecap="round" />
        <line x1="52" y1="19.2" x2="56" y2="12.3" stroke="#C084FC" strokeWidth="3.5" strokeLinecap="round" />
      </svg>
      {showText && (
        <span className="iris-logo-words">
          <strong>IRIS</strong>
          <span>AI Color Grading</span>
        </span>
      )}
    </span>
  )
}
