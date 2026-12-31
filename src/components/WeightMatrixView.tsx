import React, { useMemo, useState } from 'react';
import {
  FtlcPipelineResult,
  NUM_BINS,
  NUM_CLASSES,
  WEIGHT_BANKS,
} from '../lib/ftlcModels';

interface WeightMatrixViewProps {
  pipeline: FtlcPipelineResult;
}

function matrixColor(value: number, absMax: number): string {
  if (value === 0) return '#F1F5F9';
  const t = Math.max(-1, Math.min(1, value / (absMax || 1)));
  if (t > 0) {
    const r = Math.round(248 + (180 - 248) * t);
    const g = Math.round(250 + (83 - 250) * t);
    const b = Math.round(252 + (9 - 252) * t);
    return `rgb(${r},${g},${b})`;
  }
  const s = -t;
  const r = Math.round(248 + (29 - 248) * s);
  const g = Math.round(250 + (78 - 250) * s);
  const b = Math.round(252 + (216 - 252) * s);
  return `rgb(${r},${g},${b})`;
}

export const WeightMatrixView: React.FC<WeightMatrixViewProps> = ({ pipeline }) => {
  const [viewMode, setViewMode] = useState<'weights' | 'contributions'>('weights');
  const [selected, setSelected] = useState<{ d: number; k: number }>({
    d: pipeline.prediction,
    k: 0,
  });

  const bank = WEIGHT_BANKS[pipeline.model];
  const activePass = pipeline.passes[pipeline.activePassIndex];

  const contribAbsMax = useMemo(() => {
    let mx = 0;
    for (let d = 0; d < NUM_CLASSES; d++) {
      const row = activePass.contributions[d];
      for (let k = 0; k < NUM_BINS; k++) {
        const a = Math.abs(row[k]);
        if (a > mx) mx = a;
      }
    }
    return mx || 1;
  }, [activePass.contributions]);

  const { d, k } = selected;
  const meta = bank.meta[k];
  const weightVal = bank.weights[d][k];
  const featureVal = activePass.binFeatures[k];
  const rawBin = activePass.bins[k];
  const contribVal = activePass.contributions[d][k];
  const byteCount = pipeline.model === 'stroke' ? 384 : 278;

  return (
    <section id="weights" className="py-14 border-t border-[#E2E8F0]">
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-6">
        <div>
          <h2 className="text-2xl md:text-[28px] font-semibold tracking-tight text-[#0F172A]">
            LCG-Decoded Weight Bank
          </h2>
          <p className="text-sm text-[#475569] mt-1 max-w-2xl">
            {pipeline.model === 'stroke' ? (
              <>
                <strong className="font-medium text-[#0F172A]">384 ASCII characters</strong> pack 128 base-256 seeds (3 bytes/bin)
                that expand via the 32-bit LCG <code className="font-mono text-[13px] text-[#0F172A]">r *= 1664525</code> into 1,280 signed weights.
              </>
            ) : (
              <>
                <strong className="font-medium text-[#0F172A]">278 ASCII characters</strong> pack 128 base-97 seeds (2 or 3 bytes/bin)
                that expand via the 32-bit LCG <code className="font-mono text-[13px] text-[#0F172A]">r *= 1664525</code> into 1,280 signed weights.
              </>
            )}
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-[#E2E8F0]/60 rounded-lg w-fit shrink-0">
          <button
            type="button"
            onClick={() => setViewMode('weights')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              viewMode === 'weights'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            Weights W[d, k]
          </button>
          <button
            type="button"
            onClick={() => setViewMode('contributions')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              viewMode === 'contributions'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            Contribution W × f
          </button>
        </div>
      </div>

      <div className="bg-white border border-[#E2E8F0] rounded-lg p-4 overflow-x-auto">
        <div className="min-w-[820px]">
          {/* Band group labels */}
          <div className="grid grid-cols-[52px_repeat(4,minmax(0,1fr))] gap-1 mb-1.5 text-[10px] font-mono text-[#64748B]">
            <div />
            <div className="border-b border-[#E2E8F0] pb-0.5 text-center">Band 0 (k=0..31)</div>
            <div className="border-b border-[#E2E8F0] pb-0.5 text-center">Band 1 (k=32..63)</div>
            <div className="border-b border-[#E2E8F0] pb-0.5 text-center">Band 2 (k=64..95)</div>
            <div className="border-b border-[#E2E8F0] pb-0.5 text-center">Band 3 (k=96..127)</div>
          </div>

          {/* 10 Rows × 128 Columns */}
          <div className="flex flex-col gap-[2px]">
            {Array.from({ length: NUM_CLASSES }, (_, row) => {
              const isWinner = !pipeline.isBlank && row === pipeline.prediction;
              return (
                <div
                  key={row}
                  className="grid grid-cols-[52px_repeat(128,minmax(0,1fr))] gap-0 items-center"
                >
                  <button
                    type="button"
                    onClick={() => setSelected((prev) => ({ d: row, k: prev.k }))}
                    className={`text-xs font-mono tabular-nums text-left pr-2 h-5 flex items-center whitespace-nowrap ${
                      isWinner ? 'text-[#1D4ED8] font-semibold' : 'text-[#475569]'
                    }`}
                  >
                    d={row}
                  </button>
                  {Array.from({ length: NUM_BINS }, (_, col) => {
                    const val =
                      viewMode === 'weights'
                        ? bank.weights[row][col]
                        : activePass.contributions[row][col];
                    const absMax =
                      viewMode === 'weights' ? bank.absMax : contribAbsMax;
                    const isSel = row === d && col === k;
                    const bandGap = col > 0 && col % 32 === 0 ? 'ml-1' : '';
                    return (
                      <button
                        key={col}
                        type="button"
                        onClick={() => setSelected({ d: row, k: col })}
                        onMouseEnter={() => setSelected({ d: row, k: col })}
                        style={{ backgroundColor: matrixColor(val, absMax) }}
                        className={`h-5 w-full ${bandGap} ${
                          isSel ? 'ring-2 ring-[#0F172A] z-10 relative' : ''
                        }`}
                        aria-label={`Digit ${row}, bin ${col}: ${val.toExponential(2)}`}
                      />
                    );
                  })}
                </div>
              );
            })}
          </div>
        </div>

        {/* Selected Entry Inspector */}
        <div className="mt-4 pt-4 border-t border-[#E2E8F0] grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
          <div>
            <div className="text-[#64748B]">Stroke bin</div>
            <div className="font-mono tabular-nums text-[#0F172A] text-sm font-medium mt-0.5">
              k={k} · band {meta.band}, col {meta.col}, dir {meta.dir}
            </div>
            <div className="text-[#64748B] font-mono mt-0.5">
              θ = {(((meta.angleRad * 180) / Math.PI) % 360).toFixed(1)}°
            </div>
          </div>

          <div>
            <div className="text-[#64748B]">ASCII seed ({pipeline.model === 'stroke' ? 'base-256' : 'base-97'})</div>
            <div className="font-mono tabular-nums text-[#0F172A] text-sm font-medium mt-0.5">
              &quot;{meta.chunk}&quot; → r₀ = {meta.seed.toLocaleString()}
            </div>
            <div className="text-[#64748B] font-mono mt-0.5">
              scale byte: s − 31 = {meta.scale}
            </div>
          </div>

          <div>
            <div className="text-[#64748B]">LCG weight for digit {d}</div>
            <div className="font-mono tabular-nums text-[#0F172A] text-sm font-medium mt-0.5">
              {weightVal.toLocaleString()}
            </div>
            <div className="text-[#64748B] font-mono mt-0.5">
              step {10 - d} of 10 ({byteCount} B table)
            </div>
          </div>

          <div>
            <div className="text-[#64748B]">Live contribution (W × f[{k}])</div>
            <div className="font-mono tabular-nums text-[#0F172A] text-sm font-medium mt-0.5">
              {contribVal >= 0 ? '+' : ''}
              {(contribVal / 1e10).toFixed(3)} × 10¹⁰
            </div>
            <div className="text-[#64748B] font-mono mt-0.5">
              b={rawBin.toFixed(0)} · f={featureVal.toFixed(1)}
            </div>
          </div>
        </div>
      </div>

      <p className="text-xs text-[#64748B] mt-3">
        Notice the sign convention: C evaluates <code className="font-mono text-[#0F172A]">S[j]</code> descending and returns{' '}
        <code className="font-mono text-[#0F172A]">9 - argmax(S)</code>. Here rows are already mapped to digits{' '}
        <code className="font-mono text-[#0F172A]">d = 0..9</code> so highest row wins.
      </p>
    </section>
  );
};
