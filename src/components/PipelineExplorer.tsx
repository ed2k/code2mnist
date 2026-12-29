import React, { useEffect, useMemo, useRef, useState } from 'react';
import { IMG_SIZE, PipelineResult } from '../lib/classifier';

type StageKey = 'input' | 'grad1' | 'grad2' | 'weighted' | 'features';

interface PipelineExplorerProps {
  pipeline: PipelineResult;
}

/** Diverging scientific palette: Cobalt (#1D4ED8) <- Crisp White (#F8FAFC) -> Amber-Rust (#B45309) */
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

function sequentialColor(value: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, value));
  return [
    Math.round(15 + (248 - 15) * t),
    Math.round(23 + (250 - 23) * t),
    Math.round(42 + (252 - 42) * t),
  ];
}

const HeatmapCanvas: React.FC<{
  data: Float64Array;
  mode: 'sequential' | 'diverging';
  absMax?: number;
  label: string;
  sublabel: string;
}> = ({ data, mode, absMax = 1, label, sublabel }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const imgData = ctx.createImageData(IMG_SIZE, IMG_SIZE);
    for (let i = 0; i < IMG_SIZE * IMG_SIZE; i++) {
      const [r, g, b] =
        mode === 'sequential'
          ? sequentialColor(data[i])
          : divergingColor(data[i], absMax);
      const off = i * 4;
      imgData.data[off] = r;
      imgData.data[off + 1] = g;
      imgData.data[off + 2] = b;
      imgData.data[off + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }, [data, mode, absMax]);

  const { minV, maxV } = useMemo(() => {
    let mn = Infinity;
    let mx = -Infinity;
    for (let i = 0; i < data.length; i++) {
      if (data[i] < mn) mn = data[i];
      if (data[i] > mx) mx = data[i];
    }
    return { minV: mn, maxV: mx };
  }, [data]);

  return (
    <div className="flex flex-col gap-2">
      <div className="rounded-md overflow-hidden border border-[#E2E8F0] bg-white aspect-square w-full">
        <canvas
          ref={canvasRef}
          width={IMG_SIZE}
          height={IMG_SIZE}
          style={{ imageRendering: 'pixelated' }}
          className="w-full h-full block"
        />
      </div>
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-xs font-medium text-[#0F172A] truncate">{label}</span>
        <span className="text-[11px] font-mono tabular-nums text-[#64748B] shrink-0">
          {sublabel}
        </span>
      </div>
      <div className="text-[11px] font-mono tabular-nums text-[#64748B]">
        [{minV.toFixed(2)}, {maxV.toFixed(2)}]
      </div>
    </div>
  );
};

const STAGES: { key: StageKey; label: string; shape: string }[] = [
  { key: 'input', label: '01. Input X', shape: '(28, 28)' },
  { key: 'grad1', label: '02. d(X)', shape: '(2, 28, 28)' },
  { key: 'grad2', label: '03. d(d(X))', shape: '(3, 2, 28, 28)' },
  { key: 'weighted', label: '04. X · d(d(X))', shape: '(3, 2, 28, 28)' },
  { key: 'features', label: '05. irfftn & Slice', shape: '(57,)' },
];

export const PipelineExplorer: React.FC<PipelineExplorerProps> = ({ pipeline }) => {
  const [stage, setStage] = useState<StageKey>('grad2');
  const [hoveredFeature, setHoveredFeature] = useState<number | null>(null);

  const grad1Max = useMemo(() => {
    let mx = 0;
    for (let k = 0; k < 2; k++) {
      for (let i = 0; i < pipeline.grad1[k].length; i++) {
        mx = Math.max(mx, Math.abs(pipeline.grad1[k][i]));
      }
    }
    return mx || 1;
  }, [pipeline.grad1]);

  const grad2Max = useMemo(() => {
    let mx = 0;
    for (let i0 = 0; i0 < 3; i0++) {
      for (let i1 = 0; i1 < 2; i1++) {
        const arr = pipeline.grad2[i0][i1];
        for (let i = 0; i < arr.length; i++) mx = Math.max(mx, Math.abs(arr[i]));
      }
    }
    return mx || 1;
  }, [pipeline.grad2]);

  const weightedMax = useMemo(() => {
    let mx = 0;
    for (let i0 = 0; i0 < 3; i0++) {
      for (let i1 = 0; i1 < 2; i1++) {
        const arr = pipeline.weighted[i0][i1];
        for (let i = 0; i < arr.length; i++) mx = Math.max(mx, Math.abs(arr[i]));
      }
    }
    return mx || 1;
  }, [pipeline.weighted]);

  const featMax = useMemo(() => {
    let mx = 0;
    for (let i = 0; i < pipeline.features.length; i++) {
      mx = Math.max(mx, Math.abs(pipeline.features[i]));
    }
    return mx || 1;
  }, [pipeline.features]);

  const activeFeature =
    hoveredFeature !== null ? pipeline.featureCoords[hoveredFeature] : null;
  const activeStageMeta = STAGES.find((s) => s.key === stage)!;

  return (
    <section id="pipeline" className="py-14 border-t border-[#E2E8F0]">
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-6">
        <div>
          <h2 className="text-2xl md:text-[28px] font-semibold tracking-tight text-[#0F172A]">
            Live Computation Pipeline
          </h2>
          <p className="text-sm text-[#475569] mt-1 max-w-2xl">
            Every intermediate tensor is computed in real time from your drawing.
            Because <code className="font-mono text-[13px] text-[#0F172A]">gradient</code> returns a list of 2 arrays,
            applying it twice creates a <code className="font-mono text-[13px] text-[#0F172A]">(3, 2, 28, 28)</code> array before the inverse real FFT.
          </p>
        </div>
        <div className="text-xs font-mono tabular-nums text-[#64748B] whitespace-nowrap shrink-0">
          Active shape: <span className="text-[#0F172A]">{activeStageMeta.shape}</span>
        </div>
      </div>

      {/* Interactive Stage Segmented Tabs */}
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

      {/* Diverging Color Legend for stages 2–4 */}
      {stage !== 'input' && stage !== 'features' && (
        <div className="flex items-center gap-3 text-xs text-[#64748B] font-mono tabular-nums mb-5">
          <span>
            −{(stage === 'grad1' ? grad1Max : stage === 'grad2' ? grad2Max : weightedMax).toFixed(2)}
          </span>
          <div
            className="h-2.5 w-44 rounded-xs border border-[#E2E8F0]"
            style={{
              background:
                'linear-gradient(90deg, #1D4ED8 0%, #F8FAFC 50%, #B45309 100%)',
            }}
          />
          <span>
            +{(stage === 'grad1' ? grad1Max : stage === 'grad2' ? grad2Max : weightedMax).toFixed(2)}
          </span>
          <span className="font-sans text-[#64748B] ml-2">
            Blue = negative · White = zero · Amber = positive
          </span>
        </div>
      )}

      {/* Stage 1: Input X */}
      {stage === 'input' && (
        <div className="grid grid-cols-1 md:grid-cols-[280px_1fr] gap-8 items-start">
          <HeatmapCanvas
            data={pipeline.input}
            mode="sequential"
            label="Input X"
            sublabel="28 × 28"
          />
          <div className="pt-1 max-w-xl space-y-3 text-sm text-[#334155] leading-relaxed">
            <p>
              The classifier accepts a raw 2D grayscale array{' '}
              <code className="font-mono text-[13px] text-[#0F172A]">X</code> of shape{' '}
              <code className="font-mono text-[13px] text-[#0F172A]">(28, 28)</code>.
            </p>
            <p>
              Notice there is no input scaling or bias term anywhere in the formula:
              multiplying <code className="font-mono text-[13px] text-[#0F172A]">X</code> by any positive constant{' '}
              <em>c</em> scales <code className="font-mono text-[13px] text-[#0F172A]">X * d(d(X))</code> by{' '}
              <em>c</em><sup>3</sup>, leaving <code className="font-mono text-[13px] text-[#0F172A]">argmin</code> invariant.
            </p>
          </div>
        </div>
      )}

      {/* Stage 2: First Gradient d(X) */}
      {stage === 'grad1' && (
        <div className="grid grid-cols-2 sm:grid-cols-2 md:grid-cols-4 gap-5">
          <HeatmapCanvas
            data={pipeline.grad1[0]}
            mode="diverging"
            absMax={grad1Max}
            label="G[0] = ∂X / ∂row"
            sublabel="axis 0"
          />
          <HeatmapCanvas
            data={pipeline.grad1[1]}
            mode="diverging"
            absMax={grad1Max}
            label="G[1] = ∂X / ∂col"
            sublabel="axis 1"
          />
          <div className="col-span-2 flex flex-col justify-center text-sm text-[#334155] leading-relaxed space-y-2 md:pl-4">
            <p>
              <code className="font-mono text-[13px] text-[#0F172A]">np.gradient(X)</code> uses
              second-order central differences in the interior and first-order differences on the
              edges (<code className="font-mono text-[13px] text-[#0F172A]">edge_order=1</code>).
            </p>
            <p className="text-[#64748B]">
              Horizontal strokes light up <strong className="font-medium text-[#0F172A]">G[0]</strong>;
              vertical strokes light up <strong className="font-medium text-[#0F172A]">G[1]</strong>.
            </p>
          </div>
        </div>
      )}

      {/* Stage 3: Second Gradient d(d(X)) */}
      {stage === 'grad2' && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
          <HeatmapCanvas
            data={pipeline.grad2[0][0]}
            mode="diverging"
            absMax={grad2Max}
            label="H[0, 0]"
            sublabel="G[1] − G[0]"
          />
          <HeatmapCanvas
            data={pipeline.grad2[0][1]}
            mode="diverging"
            absMax={grad2Max}
            label="H[0, 1]"
            sublabel="G[1] − G[0]"
          />
          <HeatmapCanvas
            data={pipeline.grad2[1][0]}
            mode="diverging"
            absMax={grad2Max}
            label="H[1, 0]"
            sublabel="∂²X / ∂r²"
          />
          <HeatmapCanvas
            data={pipeline.grad2[1][1]}
            mode="diverging"
            absMax={grad2Max}
            label="H[1, 1]"
            sublabel="∂²X / ∂r∂c"
          />
          <HeatmapCanvas
            data={pipeline.grad2[2][0]}
            mode="diverging"
            absMax={grad2Max}
            label="H[2, 0]"
            sublabel="∂²X / ∂c∂r"
          />
          <HeatmapCanvas
            data={pipeline.grad2[2][1]}
            mode="diverging"
            absMax={grad2Max}
            label="H[2, 1]"
            sublabel="∂²X / ∂c²"
          />
        </div>
      )}

      {/* Stage 4: X * d(d(X)) */}
      {stage === 'weighted' && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
          <HeatmapCanvas
            data={pipeline.weighted[0][0]}
            mode="diverging"
            absMax={weightedMax}
            label="X · H[0, 0]"
            sublabel="masked diff"
          />
          <HeatmapCanvas
            data={pipeline.weighted[0][1]}
            mode="diverging"
            absMax={weightedMax}
            label="X · H[0, 1]"
            sublabel="masked diff"
          />
          <HeatmapCanvas
            data={pipeline.weighted[1][0]}
            mode="diverging"
            absMax={weightedMax}
            label="X · H[1, 0]"
            sublabel="X · ∂²X/∂r²"
          />
          <HeatmapCanvas
            data={pipeline.weighted[1][1]}
            mode="diverging"
            absMax={weightedMax}
            label="X · H[1, 1]"
            sublabel="X · ∂²X/∂r∂c"
          />
          <HeatmapCanvas
            data={pipeline.weighted[2][0]}
            mode="diverging"
            absMax={weightedMax}
            label="X · H[2, 0]"
            sublabel="X · ∂²X/∂c∂r"
          />
          <HeatmapCanvas
            data={pipeline.weighted[2][1]}
            mode="diverging"
            absMax={weightedMax}
            label="X · H[2, 1]"
            sublabel="X · ∂²X/∂c²"
          />
        </div>
      )}

      {/* Stage 5: 57 Extracted Features from fft.irfftn(...).T[:, :3].flat[:57] */}
      {stage === 'features' && (
        <div className="bg-white border border-[#E2E8F0] rounded-lg p-5">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
            <div>
              <div className="text-sm font-medium text-[#0F172A]">
                57 Extracted Features · <code className="font-mono text-xs text-[#475569]">fft.irfftn(Y).T[:, :3].flat[:57]</code>
              </div>
              <div className="text-xs text-[#64748B] mt-0.5">
                Hover a bar to inspect its exact 4D coordinate <code className="font-mono">(i0, i1, i2, i3)</code> and winning-digit contribution.
              </div>
            </div>
            <div className="text-xs font-mono tabular-nums text-[#0F172A] min-h-[18px]">
              {activeFeature ? (
                <>
                  f[{String(activeFeature.index).padStart(2, '0')}] · Z[{activeFeature.i0},{activeFeature.i1},{activeFeature.i2},{activeFeature.i3}] ={' '}
                  {activeFeature.value >= 0 ? '+' : ''}
                  {activeFeature.value.toExponential(2)}
                </>
              ) : (
                <span className="text-[#64748B]">Output shape before slice: (54, 3, 2, 3)</span>
              )}
            </div>
          </div>

          <div className="relative h-48 flex items-end gap-[2px] border-y border-[#E2E8F0] py-2">
            {/* Zero baseline */}
            <div className="absolute left-0 right-0 top-1/2 h-px bg-[#CBD5E1] pointer-events-none" />
            {pipeline.featureCoords.map((fc) => {
              const norm = fc.value / featMax; // -1..1
              const pct = Math.max(1.5, Math.abs(norm) * 48);
              const isPos = fc.value >= 0;
              const isHovered = hoveredFeature === fc.index;
              return (
                <button
                  key={fc.index}
                  type="button"
                  onMouseEnter={() => setHoveredFeature(fc.index)}
                  onMouseLeave={() => setHoveredFeature(null)}
                  onFocus={() => setHoveredFeature(fc.index)}
                  onBlur={() => setHoveredFeature(null)}
                  aria-label={`Feature ${fc.index}: ${fc.value.toExponential(2)}`}
                  className="relative flex-1 h-full group focus-visible:outline-1 focus-visible:outline-offset-0"
                >
                  <div
                    className={`absolute left-0 right-0 transition-colors rounded-[1px] ${
                      isPos
                        ? isHovered
                          ? 'bg-[#92400E]'
                          : 'bg-[#B45309]/85'
                        : isHovered
                        ? 'bg-[#1E3A8A]'
                        : 'bg-[#1D4ED8]/85'
                    }`}
                    style={
                      isPos
                        ? { bottom: '50%', height: `${pct}%` }
                        : { top: '50%', height: `${pct}%` }
                    }
                  />
                </button>
              );
            })}
          </div>

          <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-[#64748B] mt-2">
            <span>m = 0 · Z[0,0,0,0]</span>
            <span>m = 18 · Z[0,0,0,1]</span>
            <span>m = 36 · Z[0,0,0,2]</span>
            <span>m = 56 · Z[2,0,0,3]</span>
          </div>
        </div>
      )}
    </section>
  );
};
