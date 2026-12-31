import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  LETTER_IMG_SIZE,
  LettersPipelineResult,
  NUM_LETTER_FEATURES,
} from '../lib/lettersModel';

type StageKey = 'geometry' | 'complex' | 'gaussian' | 'features';

interface LettersExplorerProps {
  pipeline: LettersPipelineResult;
}

const DIR_LABELS = [
  { key: 't=0', symbol: '|', name: 'Vertical (x² − y²)' },
  { key: 't=1', symbol: '/', name: 'Diag / (−2xy)' },
  { key: 't=2', symbol: '—', name: 'Horizontal (y² − x²)' },
  { key: 't=3', symbol: '\\', name: 'Diag \\ (+2xy)' },
];

function seqCobalt(val: number, maxV: number): [number, number, number] {
  const t = maxV > 1e-9 ? Math.max(0, Math.min(1, val / maxV)) : 0;
  return [
    Math.round(248 + (29 - 248) * t),
    Math.round(250 + (78 - 250) * t),
    Math.round(252 + (216 - 252) * t),
  ];
}

function seqAmber(val: number, maxV: number): [number, number, number] {
  const t = maxV > 1e-9 ? Math.max(0, Math.min(1, val / maxV)) : 0;
  return [
    Math.round(248 + (180 - 248) * t),
    Math.round(250 + (83 - 250) * t),
    Math.round(252 + (9 - 252) * t),
  ];
}

function seqDark(val: number, maxV: number): [number, number, number] {
  const t = maxV > 1e-9 ? Math.max(0, Math.min(1, val / maxV)) : 0;
  return [
    Math.round(15 + (248 - 15) * t),
    Math.round(23 + (250 - 23) * t),
    Math.round(42 + (252 - 42) * t),
  ];
}

const MiniField: React.FC<{
  data: Float64Array;
  ramp: 'dark' | 'cobalt' | 'amber';
  maxVal: number;
  label: string;
  sublabel: string;
  overlay?: { meanX: number; meanY: number; slant: number };
}> = ({ data, ramp, maxVal, label, sublabel, overlay }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(LETTER_IMG_SIZE, LETTER_IMG_SIZE);
    for (let i = 0; i < data.length; i++) {
      const [r, g, b] =
        ramp === 'dark'
          ? seqDark(data[i], maxVal)
          : ramp === 'cobalt'
          ? seqCobalt(data[i], maxVal)
          : seqAmber(data[i], maxVal);
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [data, ramp, maxVal]);

  const slantLine = useMemo(() => {
    if (!overlay) return null;
    const cx = 14 + overlay.meanX;
    const cy = 14 + overlay.meanY;
    const x1 = cx + overlay.slant * (0 - cy);
    const x2 = cx + overlay.slant * (27 - cy);
    return {
      x1Pct: (x1 / 28) * 100,
      x2Pct: (x2 / 28) * 100,
      cxPct: ((cx + 0.5) / 28) * 100,
      cyPct: ((cy + 0.5) / 28) * 100,
    };
  }, [overlay]);

  return (
    <div className="flex flex-col gap-1.5">
      <div className="relative rounded-md overflow-hidden border border-[#E2E8F0] bg-white aspect-square w-full">
        <canvas
          ref={ref}
          width={LETTER_IMG_SIZE}
          height={LETTER_IMG_SIZE}
          style={{ imageRendering: 'pixelated' }}
          className="w-full h-full block"
        />
        {slantLine && (
          <svg
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
            className="absolute inset-0 w-full h-full pointer-events-none"
          >
            <line
              x1={slantLine.x1Pct}
              y1={0}
              x2={slantLine.x2Pct}
              y2={100}
              stroke="#3B82F6"
              strokeWidth="1.2"
              strokeDasharray="3 2"
            />
            <circle
              cx={slantLine.cxPct}
              cy={slantLine.cyPct}
              r="2.4"
              fill="#1D4ED8"
              stroke="#FFFFFF"
              strokeWidth="1"
            />
          </svg>
        )}
      </div>
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-xs font-medium text-[#0F172A] truncate">{label}</span>
        <span className="text-[11px] font-mono text-[#64748B] shrink-0">{sublabel}</span>
      </div>
    </div>
  );
};

const STAGES: { key: StageKey; label: string }[] = [
  { key: 'geometry', label: '01. Slant k' },
  { key: 'complex', label: '02. Complex -z²·iᵗ' },
  { key: 'gaussian', label: '03. Gaussian Bins b(u)' },
  { key: 'features', label: '04. 64 Features' },
];

export const LettersExplorer: React.FC<LettersExplorerProps> = ({ pipeline }) => {
  const [stage, setStage] = useState<StageKey>('complex');
  const [hoveredFeat, setHoveredFeat] = useState<number | null>(null);

  const orientMax = useMemo(() => {
    let mx = 0;
    for (let t = 0; t < 4; t++) {
      const arr = pipeline.orientMaps[t];
      for (let i = 0; i < arr.length; i++) if (arr[i] > mx) mx = arr[i];
    }
    return mx || 1;
  }, [pipeline.orientMaps]);

  const featMax = useMemo(() => {
    let mx = 0;
    for (let f = 0; f < NUM_LETTER_FEATURES; f++) {
      if (pipeline.features[f] > mx) mx = pipeline.features[f];
    }
    return mx || 1;
  }, [pipeline.features]);

  return (
    <section id="pipeline" className="py-14 border-t border-[#E2E8F0]">
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-6">
        <div>
          <h2 className="text-2xl md:text-[28px] font-semibold tracking-tight text-[#0F172A]">
            Complex Orientation &amp; Gaussian Pooling
          </h2>
          <p className="text-sm text-[#475569] mt-1 max-w-2xl">
            Squaring the complex gradient <code className="font-mono text-[13px] text-[#0F172A]">z = y + x(k − i)</code> doubles
            edge angles so opposite strokes merge into 4 undirected orientations, pooled via{' '}
            <code className="font-mono text-[13px] text-[#0F172A]">einsum</code> over 4×4 Gaussian bins.
          </p>
        </div>
        <div className="text-xs font-mono tabular-nums text-[#64748B] whitespace-nowrap shrink-0">
          28×28 · k={pipeline.slant.toFixed(3)} · 64 features
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-1 p-1 bg-[#E2E8F0]/60 rounded-lg w-fit mb-6">
        {STAGES.map((s) => (
          <button
            key={s.key}
            type="button"
            onClick={() => setStage(s.key)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              stage === s.key
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            {s.label}
          </button>
        ))}
      </div>

      {/* Stage 1: Slant k */}
      {stage === 'geometry' && (
        <div className="grid grid-cols-1 md:grid-cols-[260px_1fr] gap-8 items-start">
          <MiniField
            data={pipeline.grid}
            ramp="dark"
            maxVal={255}
            label="Input X"
            sublabel="i = [-14..13]"
            overlay={{
              meanX: pipeline.meanX,
              meanY: pipeline.meanY,
              slant: pipeline.slant,
            }}
          />
          <div className="space-y-4 max-w-xl">
            <p className="text-sm text-[#334155] leading-relaxed">
              Coordinate grid <code className="font-mono text-[13px] text-[#0F172A]">i = c_[-14:14]</code> places
              the origin near the center of the 28×28 frame. Because EMNIST Letters are pre-centered, the
              classifier estimates shear directly with <code className="font-mono text-[13px] text-[#0F172A]">k = m(i·iᵀ) / m(i·i)</code>{' '}
              without subtracting the mean—saving precious bytes.
            </p>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-3 border-t border-[#E2E8F0] text-xs">
              <div>
                <div className="text-[#64748B]">Mass sum(X)</div>
                <div className="font-mono text-sm font-medium text-[#0F172A] tabular-nums mt-0.5">
                  {Math.round(pipeline.mass).toLocaleString()}
                </div>
              </div>
              <div>
                <div className="text-[#64748B]">m(iᵀ) (X shift)</div>
                <div className="font-mono text-sm font-medium text-[#0F172A] tabular-nums mt-0.5">
                  {pipeline.meanX >= 0 ? '+' : ''}
                  {pipeline.meanX.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-[#64748B]">m(i) (Y shift)</div>
                <div className="font-mono text-sm font-medium text-[#0F172A] tabular-nums mt-0.5">
                  {pipeline.meanY >= 0 ? '+' : ''}
                  {pipeline.meanY.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-[#64748B]">Slant k</div>
                <div className="font-mono text-sm font-medium text-[#1D4ED8] tabular-nums mt-0.5">
                  {pipeline.slant >= 0 ? '+' : ''}
                  {pipeline.slant.toFixed(3)}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Stage 2: 4 Undirected Complex Squared-Gradient Maps */}
      {stage === 'complex' && (
        <div className="space-y-4">
          <p className="text-xs text-[#64748B] max-w-2xl">
            Let <code className="font-mono text-[#0F172A]">Y = ∂X/∂r + k·∂X/∂c</code> and{' '}
            <code className="font-mono text-[#0F172A]">X = ∂X/∂c</code>. Multiplying{' '}
            <code className="font-mono text-[#0F172A]">-z² = (X² − Y²) + 2XY·i</code> by{' '}
            <code className="font-mono text-[#0F172A]">1j**t</code> isolates four stroke axes invariant to light/dark polarity, then clips and raises to 0.6.
          </p>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 max-w-3xl">
            {DIR_LABELS.map((d, t) => (
              <MiniField
                key={d.key}
                data={pipeline.orientMaps[t]}
                ramp="cobalt"
                maxVal={orientMax}
                label={`${d.symbol} ${d.name}`}
                sublabel={d.key}
              />
            ))}
          </div>
        </div>
      )}

      {/* Stage 3: 4 Row & 4 Deskewed Column Gaussian Bins */}
      {stage === 'gaussian' && (
        <div className="space-y-6">
          <div>
            <div className="text-xs font-medium text-[#0F172A] mb-2">
              Row Gaussian weights · <code className="font-mono text-[#475569]">b(i)</code>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 max-w-3xl">
              {pipeline.rowBins.map((bin, idx) => (
                <MiniField
                  key={idx}
                  data={bin}
                  ramp="cobalt"
                  maxVal={1}
                  label={`Row bin a=${idx}`}
                  sublabel={`t=${idx}`}
                />
              ))}
            </div>
          </div>
          <div>
            <div className="text-xs font-medium text-[#0F172A] mb-2">
              Deskewed column Gaussian weights · <code className="font-mono text-[#475569]">b(i.T − k·i)</code>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 max-w-3xl">
              {pipeline.colBins.map((bin, idx) => (
                <MiniField
                  key={idx}
                  data={bin}
                  ramp="amber"
                  maxVal={1}
                  label={`Col bin b=${idx}`}
                  sublabel={`t=${idx}`}
                />
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Stage 4: 4×4 Spatial Grid × 4 Undirected Orientations = 64 Features */}
      {stage === 'features' && (
        <div className="bg-white border border-[#E2E8F0] rounded-lg p-5">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
            <div className="text-xs text-[#64748B]">
              4 row bins × 4 col bins × 4 orientations after <code className="font-mono text-[#0F172A]">(** 0.7)</code> compression
            </div>
            <div className="text-xs font-mono tabular-nums text-[#0F172A] min-h-[18px]">
              {hoveredFeat !== null ? (
                <>
                  f[{hoveredFeat}] · row {hoveredFeat >> 4}, col {(hoveredFeat >> 2) & 3},{' '}
                  {DIR_LABELS[hoveredFeat & 3].symbol} ({DIR_LABELS[hoveredFeat & 3].key}) ={' '}
                  {pipeline.features[hoveredFeat].toFixed(1)}
                </>
              ) : (
                <span className="text-[#64748B]">Hover a bar to inspect feature value</span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-4 gap-2 sm:gap-3 max-w-[560px] mx-auto">
            {Array.from({ length: 16 }, (_, cell) => {
              const r = cell >> 2;
              const c = cell & 3;
              const base = cell * 4;
              return (
                <div
                  key={cell}
                  className="aspect-square rounded-md border border-[#E2E8F0] bg-[#F8FAFC] p-2.5 flex flex-col justify-between"
                >
                  <span className="text-[9px] font-mono text-[#94A3B8]">
                    {r},{c}
                  </span>
                  <div className="flex-1 flex items-end justify-around gap-1 pt-1">
                    {DIR_LABELS.map((dl, d) => {
                      const idx = base + d;
                      const val = pipeline.features[idx];
                      const pct = Math.max(4, (val / featMax) * 100);
                      const isHov = hoveredFeat === idx;
                      return (
                        <button
                          key={d}
                          type="button"
                          onMouseEnter={() => setHoveredFeat(idx)}
                          onMouseLeave={() => setHoveredFeat(null)}
                          aria-label={`Row ${r} Col ${c} ${dl.name}: ${val.toFixed(1)}`}
                          className="flex-1 h-full flex flex-col items-center justify-end gap-0.5"
                        >
                          <div
                            className={`w-full rounded-[1px] transition-colors ${
                              isHov ? 'bg-[#B45309]' : 'bg-[#1D4ED8]/85'
                            }`}
                            style={{ height: `${pct}%` }}
                          />
                          <span className="text-[9px] font-mono text-[#64748B] leading-none">
                            {dl.symbol}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
};
