import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  FtlcPipelineResult,
  NUM_BINS,
  PassResult,
  WEIGHT_BANKS,
} from '../lib/ftlcModels';

type StageKey = 'geometry' | 'gradients' | 'mass' | 'strokes';

interface PipelineExplorerProps {
  pipeline: FtlcPipelineResult;
}

function divergingColor(value: number, absMax: number): [number, number, number] {
  if (absMax < 1e-12) return [248, 250, 252];
  const t = Math.max(-1, Math.min(1, value / absMax));
  if (t >= 0) {
    return [
      Math.round(248 + (180 - 248) * t),
      Math.round(250 + (83 - 250) * t),
      Math.round(252 + (9 - 252) * t),
    ];
  }
  const s = -t;
  return [
    Math.round(248 + (29 - 248) * s),
    Math.round(250 + (78 - 250) * s),
    Math.round(252 + (216 - 252) * s),
  ];
}

function sequentialColor(value: number, maxVal: number, lightBg = false): [number, number, number] {
  const t = maxVal > 1e-9 ? Math.max(0, Math.min(1, value / maxVal)) : 0;
  if (lightBg) {
    // Crisp white -> Cobalt (#1D4ED8)
    return [
      Math.round(248 + (29 - 248) * t),
      Math.round(250 + (78 - 250) * t),
      Math.round(252 + (216 - 252) * t),
    ];
  }
  // Obsidian -> White
  return [
    Math.round(15 + (248 - 15) * t),
    Math.round(23 + (250 - 23) * t),
    Math.round(42 + (252 - 42) * t),
  ];
}

const FieldCanvas: React.FC<{
  data: Float64Array;
  size: number;
  mode: 'seq-dark' | 'seq-cobalt' | 'diverging';
  maxVal?: number;
  label: string;
  sublabel: string;
  overlay?: { cx: number; cy: number; slant: number };
}> = ({ data, size, mode, maxVal = 1, label, sublabel, overlay }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const imgData = ctx.createImageData(size, size);
    for (let i = 0; i < size * size; i++) {
      const [r, g, b] =
        mode === 'diverging'
          ? divergingColor(data[i], maxVal)
          : sequentialColor(data[i], maxVal, mode === 'seq-cobalt');
      const off = i * 4;
      imgData.data[off] = r;
      imgData.data[off + 1] = g;
      imgData.data[off + 2] = b;
      imgData.data[off + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }, [data, size, mode, maxVal]);

  const { minV, maxV } = useMemo(() => {
    let mn = Infinity;
    let mx = -Infinity;
    for (let i = 0; i < data.length; i++) {
      if (data[i] < mn) mn = data[i];
      if (data[i] > mx) mx = data[i];
    }
    return { minV: mn, maxV: mx };
  }, [data]);

  // Compute deskew axis endpoints in percentage coordinates
  const slantLine = useMemo(() => {
    if (!overlay) return null;
    const x0 = overlay.cx + overlay.slant * (0 - overlay.cy);
    const x1 = overlay.cx + overlay.slant * (size - 1 - overlay.cy);
    return {
      x1Pct: (x0 / size) * 100,
      y1Pct: 0,
      x2Pct: (x1 / size) * 100,
      y2Pct: 100,
      cxPct: ((overlay.cx + 0.5) / size) * 100,
      cyPct: ((overlay.cy + 0.5) / size) * 100,
    };
  }, [overlay, size]);

  return (
    <div className="flex flex-col gap-2">
      <div className="relative rounded-md overflow-hidden border border-[#E2E8F0] bg-white aspect-square w-full">
        <canvas
          ref={canvasRef}
          width={size}
          height={size}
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
              y1={slantLine.y1Pct}
              x2={slantLine.x2Pct}
              y2={slantLine.y2Pct}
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
        <span className="text-[11px] font-mono tabular-nums text-[#64748B] shrink-0">
          {sublabel}
        </span>
      </div>
      <div className="text-[11px] font-mono tabular-nums text-[#64748B]">
        [{minV.toFixed(1)}, {maxV.toFixed(1)}]
      </div>
    </div>
  );
};

const MiniRotCanvas: React.FC<{ pass: PassResult }> = ({ pass }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(pass.size, pass.size);
    for (let i = 0; i < pass.size * pass.size; i++) {
      const [r, g, b] = sequentialColor(pass.grid[i], 255, false);
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [pass]);

  return (
    <canvas
      ref={ref}
      width={pass.size}
      height={pass.size}
      style={{ imageRendering: 'pixelated' }}
      className="w-16 h-16 rounded-sm border border-[#CBD5E1] shrink-0 block"
    />
  );
};

const STAGES: { key: StageKey; label: string }[] = [
  { key: 'geometry', label: '01. Slant & Centroid' },
  { key: 'gradients', label: '02. Oriented Gradients' },
  { key: 'mass', label: '03. Mass Map (10R/m)' },
  { key: 'strokes', label: '04. 128 Stroke Bins' },
];

export const PipelineExplorer: React.FC<PipelineExplorerProps> = ({ pipeline }) => {
  const [stage, setStage] = useState<StageKey>('strokes');
  const [selectedRotIdx, setSelectedRotIdx] = useState<number | null>(null);
  const [hoveredBin, setHoveredBin] = useState<number | null>(null);

  const effectivePassIdx =
    pipeline.model === 'jointspin' &&
    selectedRotIdx !== null &&
    selectedRotIdx < pipeline.passes.length
      ? selectedRotIdx
      : pipeline.activePassIndex;

  const pass = pipeline.passes[effectivePassIdx];
  const bank = WEIGHT_BANKS[pipeline.model];

  const gradAbsMax = useMemo(() => {
    let mx = 0;
    for (let i = 0; i < pass.gx.length; i++) {
      mx = Math.max(mx, Math.abs(pass.gx[i]), Math.abs(pass.gy[i]));
    }
    return mx || 1;
  }, [pass.gx, pass.gy]);

  const magMax = useMemo(() => {
    let mx = 0;
    for (let i = 0; i < pass.gradMag.length; i++) mx = Math.max(mx, pass.gradMag[i]);
    return mx || 1;
  }, [pass.gradMag]);

  const binMax = useMemo(() => {
    let mx = 0;
    for (let k = 0; k < NUM_BINS; k++) mx = Math.max(mx, pass.bins[k]);
    return mx || 1;
  }, [pass.bins]);

  const hoveredMeta = hoveredBin !== null ? bank.meta[hoveredBin] : null;

  return (
    <section id="pipeline" className="py-14 border-t border-[#E2E8F0]">
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-6">
        <div>
          <h2 className="text-2xl md:text-[28px] font-semibold tracking-tight text-[#0F172A]">
            Oriented Stroke Pipeline
          </h2>
          <p className="text-sm text-[#475569] mt-1 max-w-2xl">
            Instead of neural layers or FFTs, FTLC-MNIST deskews the image, computes directional
            gradient cones (<code className="font-mono text-[13px] text-[#0F172A]">cos &gt; 0.6</code>), and pools
            them into 128 soft bins (<code className="font-mono text-[13px] text-[#0F172A]">4 × 4 × 8</code>).
          </p>
        </div>
        <div className="text-xs font-mono tabular-nums text-[#64748B] whitespace-nowrap shrink-0">
          {pass.size}×{pass.size} pass · rot={pass.rotationDeg}° · a={pass.slant.toFixed(3)}
        </div>
      </div>

      {/* Quarter-Turn 4-Orientation Pass Strip */}
      {pipeline.model === 'jointspin' && (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 mb-6">
          {pipeline.passes.map((p, idx) => {
            const isWin = !pipeline.isBlank && idx === pipeline.activePassIndex;
            const isViewing = idx === effectivePassIdx;
            return (
              <button
                key={p.rotationDeg}
                type="button"
                onClick={() => setSelectedRotIdx(idx)}
                className={`flex items-center gap-3 p-3 rounded-lg border text-left transition-colors ${
                  isViewing
                    ? 'bg-white border-[#1D4ED8] shadow-xs'
                    : 'bg-white border-[#E2E8F0] hover:border-[#94A3B8]'
                }`}
              >
                <MiniRotCanvas pass={p} />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-mono font-medium text-[#0F172A]">
                      {p.rotationDeg}° pass
                    </span>
                    {isWin && (
                      <span className="text-[11px] font-medium text-[#1D4ED8] shrink-0">
                        Winner
                      </span>
                    )}
                  </div>
                  <div className="font-mono text-sm font-semibold text-[#0F172A] mt-0.5 tabular-nums">
                    {pipeline.isBlank ? '—' : `pred ${p.bestDigit}`}
                  </div>
                  <div className="font-mono text-[11px] text-[#64748B] tabular-nums truncate">
                    {pipeline.isBlank ? '0.00' : `${(p.bestScore / 1e10).toFixed(2)} ×10¹⁰`}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      )}

      {/* Stage Selector Tabs */}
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

      {/* Stage 1: Slant & Centroid */}
      {stage === 'geometry' && (
        <div className="grid grid-cols-1 md:grid-cols-[260px_1fr] gap-8 items-start">
          <FieldCanvas
            data={pass.grid}
            size={pass.size}
            mode="seq-dark"
            maxVal={255}
            label={`Input tile (${pass.rotationDeg}°)`}
            sublabel={`${pass.size} × ${pass.size}`}
            overlay={{ cx: pass.cx, cy: pass.cy, slant: pass.slant }}
          />
          <div className="space-y-4 max-w-xl">
            <p className="text-sm text-[#334155] leading-relaxed">
              First, the classifier computes weighted image moments to find the digit&apos;s
              center of mass and estimates a shear/slant slope{' '}
              <code className="font-mono text-[13px] text-[#0F172A]">a = 0.75 · Cov(x,y) / Var(y)</code>.
              Both the vertical gradient and horizontal bin coordinates are deskewed by{' '}
              <code className="font-mono text-[13px] text-[#0F172A]">a</code>.
            </p>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-3 border-t border-[#E2E8F0] text-xs">
              <div>
                <div className="text-[#64748B]">Total mass (m)</div>
                <div className="font-mono text-sm font-medium text-[#0F172A] tabular-nums mt-0.5">
                  {Math.round(pass.mass).toLocaleString()}
                </div>
              </div>
              <div>
                <div className="text-[#64748B]">Centroid X</div>
                <div className="font-mono text-sm font-medium text-[#0F172A] tabular-nums mt-0.5">
                  {pass.cx.toFixed(2)} px
                </div>
              </div>
              <div>
                <div className="text-[#64748B]">Centroid Y</div>
                <div className="font-mono text-sm font-medium text-[#0F172A] tabular-nums mt-0.5">
                  {pass.cy.toFixed(2)} px
                </div>
              </div>
              <div>
                <div className="text-[#64748B]">Slant slope (a)</div>
                <div className="font-mono text-sm font-medium text-[#1D4ED8] tabular-nums mt-0.5">
                  {pass.slant >= 0 ? '+' : ''}
                  {pass.slant.toFixed(3)}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Stage 2: Gradients */}
      {stage === 'gradients' && (
        <div className="space-y-4">
          <div className="flex items-center gap-3 text-xs text-[#64748B] font-mono tabular-nums">
            <span>−{gradAbsMax.toFixed(0)}</span>
            <div
              className="h-2.5 w-44 rounded-xs border border-[#E2E8F0]"
              style={{
                background: 'linear-gradient(90deg, #1D4ED8 0%, #F8FAFC 50%, #B45309 100%)',
              }}
            />
            <span>+{gradAbsMax.toFixed(0)}</span>
            <span className="font-sans ml-2">Blue = negative · White = zero · Amber = positive</span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-5 max-w-3xl">
            <FieldCanvas
              data={pass.gx}
              size={pass.size}
              mode="diverging"
              maxVal={gradAbsMax}
              label="gx = p[i+1] − p[i−1]"
              sublabel="horizontal"
            />
            <FieldCanvas
              data={pass.gy}
              size={pass.size}
              mode="diverging"
              maxVal={gradAbsMax}
              label="gy = dy + a · gx"
              sublabel="deskewed vert"
            />
            <FieldCanvas
              data={pass.gradMag}
              size={pass.size}
              mode="seq-cobalt"
              maxVal={magMax}
              label="hypot(gx, gy)"
              sublabel="magnitude"
            />
          </div>
        </div>
      )}

      {/* Stage 3: Cumulative Mass Map */}
      {stage === 'mass' && (
        <div className="grid grid-cols-1 md:grid-cols-[260px_1fr] gap-8 items-start">
          <FieldCanvas
            data={pass.massMap}
            size={pass.size}
            mode="seq-cobalt"
            maxVal={10}
            label="Cumulative mass 10·R/m"
            sublabel="0 → 10"
          />
          <div className="space-y-3 text-sm text-[#334155] leading-relaxed max-w-xl pt-1">
            <p>
              Because the C loop <code className="font-mono text-[13px] text-[#0F172A]">F(i, ...)</code> counts
              <strong className="font-medium text-[#0F172A]"> downward</strong> from the bottom row to the top,
              <code className="font-mono text-[13px] text-[#0F172A]"> R += p[i]</code> accumulates the cumulative ink
              mass beneath every pixel.
            </p>
            <p>
              Blending raw row position with <code className="font-mono text-[13px] text-[#0F172A]">10·R/m</code>{' '}
              creates a soft mass-equalized vertical coordinate, making the 4 vertical pooling bands resilient
              to uneven stroke heights and top/bottom loops.
            </p>
          </div>
        </div>
      )}

      {/* Stage 4: 4×4 Spatial Grid of 8-Direction Orientation Roses */}
      {stage === 'strokes' && (
        <div className="bg-white border border-[#E2E8F0] rounded-lg p-5">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
            <div className="text-xs text-[#64748B]">
              4 vertical bands × 4 deskewed columns × 8 compass directions (<code className="font-mono text-[#0F172A]">t = k·0.7854 + 0.1</code>)
            </div>
            <div className="text-xs font-mono tabular-nums text-[#0F172A] min-h-[18px]">
              {hoveredMeta && hoveredBin !== null ? (
                <>
                  k={hoveredBin} (band {hoveredMeta.band}, col {hoveredMeta.col}, dir {hoveredMeta.dir}) ·{' '}
                  {(((hoveredMeta.angleRad * 180) / Math.PI) % 360).toFixed(0)}° · b={pass.bins[hoveredBin].toFixed(0)} · b<sup>0.4</sup>={Math.pow(pass.bins[hoveredBin], 0.4).toFixed(1)}
                </>
              ) : (
                <span className="text-[#64748B]">Hover any spoke to inspect bin value</span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-4 gap-2 sm:gap-3 max-w-[540px] mx-auto">
            {Array.from({ length: 16 }, (_, cellIdx) => {
              const band = cellIdx >> 2;
              const col = cellIdx & 3;
              const baseK = band * 32 + col * 8;
              return (
                <div
                  key={cellIdx}
                  className="aspect-square rounded-md border border-[#E2E8F0] bg-[#F8FAFC] relative p-1"
                >
                  <span className="absolute top-1 left-1.5 text-[9px] font-mono text-[#94A3B8]">
                    {band},{col}
                  </span>
                  <svg viewBox="-50 -50 100 100" className="w-full h-full">
                    <circle cx="0" cy="0" r="38" fill="none" stroke="#E2E8F0" strokeWidth="1" />
                    <circle cx="0" cy="0" r="19" fill="none" stroke="#E2E8F0" strokeWidth="0.7" strokeDasharray="2 2" />
                    {Array.from({ length: 8 }, (_, dir) => {
                      const k = baseK + dir;
                      const val = pass.bins[k];
                      const norm = Math.pow(val / binMax, 0.55); // gentle visual scaling
                      const rOuter = 6 + norm * 33;
                      const ang = bank.meta[k].angleRad;
                      const x2 = Math.cos(ang) * rOuter;
                      const y2 = Math.sin(ang) * rOuter;
                      const isHov = hoveredBin === k;
                      return (
                        <g
                          key={dir}
                          className="cursor-pointer"
                          onMouseEnter={() => setHoveredBin(k)}
                          onMouseLeave={() => setHoveredBin(null)}
                        >
                          <line
                            x1="0"
                            y1="0"
                            x2={Math.cos(ang) * 40}
                            y2={Math.sin(ang) * 40}
                            stroke="transparent"
                            strokeWidth="12"
                          />
                          <line
                            x1="0"
                            y1="0"
                            x2={x2}
                            y2={y2}
                            stroke={
                              isHov
                                ? '#B45309'
                                : val > 0
                                ? '#1D4ED8'
                                : '#CBD5E1'
                            }
                            strokeWidth={isHov ? 5.5 : 3.5}
                            strokeLinecap="round"
                            strokeOpacity={val > 0 ? 0.35 + norm * 0.65 : 0.6}
                          />
                        </g>
                      );
                    })}
                    <circle cx="0" cy="0" r="2.2" fill="#0F172A" />
                  </svg>
                </div>
              );
            })}
          </div>
          <div className="text-[11px] text-[#64748B] text-center mt-3">
            Rows = vertical bands 0–3 (mass-equalized) · Columns = deskewed horizontal slices 0–3 · Spoke length ∝ b[k]<sup>0.55</sup>
          </div>
        </div>
      )}
    </section>
  );
};
