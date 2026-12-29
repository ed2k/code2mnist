import React, { useMemo, useState } from 'react';
import {
  NUM_CLASSES,
  NUM_FEATURES,
  PipelineResult,
  WEIGHT_ABS_MAX,
  WEIGHT_BYTES,
  WEIGHT_BYTES_STR,
  WEIGHT_EXACT_DIGITS,
  WEIGHT_MATRIX,
  WEIGHT_MATRIX_BIGINT,
} from '../lib/classifier';

interface WeightMatrixViewProps {
  pipeline: PipelineResult;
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
  const [selected, setSelected] = useState<{ d: number; m: number }>({
    d: pipeline.prediction,
    m: 0,
  });

  const contribAbsMax = useMemo(() => {
    let mx = 0;
    for (let d = 0; d < NUM_CLASSES; d++) {
      for (let m = 0; m < NUM_FEATURES; m++) {
        mx = Math.max(mx, Math.abs(pipeline.contributions[d][m]));
      }
    }
    return mx || 1;
  }, [pipeline.contributions]);

  const { d, m } = selected;
  const char = WEIGHT_BYTES_STR[m];
  const byteVal = WEIGHT_BYTES[m];
  const exp = 11 + d;
  const bigVal = WEIGHT_MATRIX_BIGINT[d][m];
  const exactDigits = WEIGHT_EXACT_DIGITS[d][m];
  const featureVal = pipeline.features[m];
  const termContrib = pipeline.contributions[d][m];
  const hexVal =
    (bigVal < 0n ? '-' : '') + '0x' + (bigVal < 0n ? -bigVal : bigVal).toString(16).toUpperCase();

  return (
    <section id="weights" className="py-14 border-t border-[#E2E8F0]">
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-6">
        <div>
          <h2 className="text-2xl md:text-[28px] font-semibold tracking-tight text-[#0F172A]">
            57-Byte Overflow Weight Matrix
          </h2>
          <p className="text-sm text-[#475569] mt-1 max-w-2xl">
            Raising 57 printable ASCII bytes to powers <code className="font-mono text-[13px] text-[#0F172A]">11..20</code> overflows signed 64-bit integers,
            expanding 57 characters into 570 signed weights via <code className="font-mono text-[13px] text-[#0F172A]">BigInt.asIntN(64, byte ** exp)</code>.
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
            Weights W[d, m]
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
            Live Contribution W × f
          </button>
        </div>
      </div>

      {/* Scrollable Heatmap Grid */}
      <div className="bg-white border border-[#E2E8F0] rounded-lg p-4 overflow-x-auto">
        <div className="min-w-[820px]">
          {/* ASCII Character Column Headers */}
          <div className="grid grid-cols-[64px_repeat(57,minmax(0,1fr))] gap-[1px] mb-1">
            <div className="text-[11px] font-mono text-[#64748B] flex items-end pb-1">
              d \ byte
            </div>
            {WEIGHT_BYTES_STR.split('').map((ch, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => setSelected((prev) => ({ d: prev.d, m: idx }))}
                title={`Index ${idx}: '${ch}' (ASCII ${WEIGHT_BYTES[idx]})`}
                className={`text-[10px] font-mono h-5 flex items-center justify-center rounded-xs transition-colors ${
                  idx === m
                    ? 'bg-[#0F172A] text-white'
                    : ch === '0' || ch === ' '
                    ? 'text-[#B45309] font-semibold hover:bg-[#FEF3C7]'
                    : 'text-[#64748B] hover:bg-[#F1F5F9]'
                }`}
              >
                {ch === ' ' ? '␣' : ch}
              </button>
            ))}
          </div>

          {/* 10 Rows (Digits 0–9) */}
          <div className="flex flex-col gap-[2px]">
            {Array.from({ length: NUM_CLASSES }, (_, row) => {
              const isWinner = !pipeline.isBlank && row === pipeline.prediction;
              return (
                <div
                  key={row}
                  className="grid grid-cols-[64px_repeat(57,minmax(0,1fr))] gap-[1px] items-center"
                >
                  <button
                    type="button"
                    onClick={() => setSelected((prev) => ({ d: row, m: prev.m }))}
                    className={`text-xs font-mono tabular-nums text-left pr-2 h-6 flex items-center gap-1.5 whitespace-nowrap ${
                      isWinner ? 'text-[#1D4ED8] font-semibold' : 'text-[#475569]'
                    }`}
                  >
                    <span>d={row}</span>
                    <span className="text-[10px] text-[#94A3B8]">^{11 + row}</span>
                  </button>
                  {Array.from({ length: NUM_FEATURES }, (_, col) => {
                    const val =
                      viewMode === 'weights'
                        ? WEIGHT_MATRIX[row][col]
                        : pipeline.contributions[row][col];
                    const absMax =
                      viewMode === 'weights' ? WEIGHT_ABS_MAX : contribAbsMax;
                    const isSel = row === d && col === m;
                    return (
                      <button
                        key={col}
                        type="button"
                        onClick={() => setSelected({ d: row, m: col })}
                        onMouseEnter={() => setSelected({ d: row, m: col })}
                        style={{ backgroundColor: matrixColor(val, absMax) }}
                        className={`h-6 w-full rounded-[1px] transition-transform ${
                          isSel ? 'ring-2 ring-[#0F172A] z-10 relative' : ''
                        }`}
                        aria-label={`Digit ${row}, byte ${col} (${WEIGHT_BYTES_STR[col]}): ${val.toExponential(2)}`}
                      />
                    );
                  })}
                </div>
              );
            })}
          </div>
        </div>

        {/* Selected Cell Inspector */}
        <div className="mt-4 pt-4 border-t border-[#E2E8F0] grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
          <div>
            <div className="text-[#64748B]">Selected entry</div>
            <div className="font-mono tabular-nums text-[#0F172A] text-sm font-medium mt-0.5">
              W[{d}, {m}] · '{char === ' ' ? '␣' : char}' (ASCII {byteVal})<sup>{exp}</sup>
            </div>
            <div className="text-[#64748B] mt-0.5">
              Exact integer has {exactDigits} decimal digits
            </div>
          </div>

          <div className="lg:col-span-2">
            <div className="text-[#64748B]">Signed 64-bit wrap (BigInt.asIntN)</div>
            <div className="font-mono tabular-nums text-[#0F172A] text-sm font-medium mt-0.5 break-all">
              {bigVal.toString()}
            </div>
            <div className="font-mono tabular-nums text-[#64748B] mt-0.5">
              {hexVal}
              {bigVal === 0n && ' · Divisible by 2⁶⁴ (annihilated)'}
            </div>
          </div>

          <div>
            <div className="text-[#64748B]">Term contribution (W × f[{m}])</div>
            <div className="font-mono tabular-nums text-[#0F172A] text-sm font-medium mt-0.5">
              {termContrib >= 0 ? '+' : ''}
              {(termContrib / 1e17).toFixed(4)} × 10¹⁷
            </div>
            <div className="font-mono tabular-nums text-[#64748B] mt-0.5">
              f[{m}] = {featureVal.toExponential(2)}
            </div>
          </div>
        </div>
      </div>

      <p className="text-xs text-[#64748B] mt-3">
        Notice columns <code className="font-mono text-[#B45309]">'0'</code> (48 = 3×2⁴, zero for exp ≥ 16) and{' '}
        <code className="font-mono text-[#B45309]">'␣'</code> (32 = 2⁵, zero for exp ≥ 13): powers of two wrap straight to exact zero modulo 2⁶⁴.
      </p>
    </section>
  );
};
