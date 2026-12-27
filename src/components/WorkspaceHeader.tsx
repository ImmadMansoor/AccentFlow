import { memo, type ReactNode } from "react";

interface Props {
  scene: "mic" | "accent" | "studio";
  title: string;
  description: string;
  status: string;
  active?: boolean;
  children: ReactNode;
}

const LightField = memo(function LightField() {
  return (
    <div className="light-field" aria-hidden="true">
      <svg viewBox="0 0 1150 260" preserveAspectRatio="none">
        {Array.from({ length: 36 }, (_, i) => (
          <path key={i}
            d={`M 205 ${300 + i * 2} C 565 ${285 - i * 5} 693 ${-23 + i * 4} 822 ${94 + i * 2} S 1030 ${211 - i * 6} 1200 ${-100 + i * 4}`}
            fill="none" stroke="#fff7d9" strokeWidth=".72" opacity={.36 - i * .009}
          />
        ))}
      </svg>
    </div>
  );
});

export function WorkspaceHeader({ scene, title, description, status, active, children }: Props) {
  return (
    <header className={`workspace-header scene-${scene}`}>
      <LightField />
      <div className="hero-copy">
        <span className="mode-label" data-active={active}><i />{status}</span>
        <h2>{title}</h2>
        <p>{description}</p>
        <div className="hero-actions">{children}</div>
      </div>
    </header>
  );
}
