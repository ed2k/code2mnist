import React, { useMemo, useState } from 'react';
import {
  LETTER_WEIGHT_ABS_MAX,
  LETTER_WEIGHTS,
  LETTER_WEIGHTS_BIGINT,
  LETTERS_WEIGHT_STR,
  LettersPipelineResult,
  NUM_LETTER_FEATURES,
  NUM_TEMPLATES,
  TEMPLATE_META,
} from '../lib/lettersModel';

interface LettersWeightViewProps {
  pipeline: LettersPipelineResult;
}

function cellColor(value: number, absMax: number): string {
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

export const LettersWeightView: React.FC<LettersWeightViewProps> = ({ pipeline }) => {
  const [viewMode, setViewMode] = useState<'weights' | 'contributions'>('weights');
  const [selected, setSelected] = useState<{ t: number; f: number }>({
    t: pipeline.winningTemplate,
    f: 0,
  });

  const contribAbsMax = useMemo(() => {
    let mx = 0;
    for (let t = 0; t < NUM_TEMPLATES; t++) {
      const row = pipeline.contributions[t];
      for (let f = 0; f < NUM_LETTER_FEATURES; f++) {
        const a = Math.abs(row[f]);
        if (a > mx) mx = a;
      }
    }
    return mx || 1;
  }, [pipeline.contributions]);

  const { t, f } = selected;
  const meta = TEMPLATE_META[t];
  const charIdx = t * 8 + (f >> 3);
  const ch = LETTERS_WEIGHT_STR[charIdx];
  const codePt = LETTERS_WEIGHT_STR.charCodeAt(charIdx);
  const exp = 12 + (f & 7);
  const bigVal = LETTER_WEIGHTS_BIGINT[t][f];
  const featVal = pipeline.features[f];
  const termVal = pipeline.contributions[t][f];

  return (
    <section id="weights" className="py-14 border-t border-[#E2E8F0]">
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-6">
        <div>
          <h2 className="text-2xl md:text-[28px] font-semibold tracking-tight text-[#0F172A]">
            41 × 64 CP850 Overflow Template Matrix
          </h2>
          <p className="text-sm text-[#475569] mt-1 max-w-2xl">
            328 Unicode characters raised to powers <code className="font-mono text-[13px] text-[#0F172A]">12..19</code> wrap
            as signed 64-bit integers into 41 templates. Index <code className="font-mono text-[13px] text-[#0F172A]">t</code> maps
            to A–Z via <code className="font-mono text-[13px] text-[#0F172A]">(16t + 3) % 73 % 26</code>—giving 15 letters two template slots each.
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
            Weights W[t, f]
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
        <div className="min-w-[780px]">
          <div className="grid grid-cols-[66px_repeat(4,minmax(0,1fr))] gap-1 mb-1.5 text-[10px] font-mono text-[#64748B]">
            <div />
            <div className="border-b border-[#E2E8F0] pb-0.5 text-center">Row 0 (f=0..15)</div>
            <div className="border-b border-[#E2E8F0] pb-0.5 text-center">Row 1 (f=16..31)</div>
            <div className="border-b border-[#E2E8F0] pb-0.5 text-center">Row 2 (f=32..47)</div>
            <div className="border-b border-[#E2E8F0] pb-0.5 text-center">Row 3 (f=48..63)</div>
          </div>

          <div className="flex flex-col gap-[1px]">
            {Array.from({ length: NUM_TEMPLATES }, (_, row) => {
              const rm = TEMPLATE_META[row];
              const isWin = !pipeline.isBlank && row === pipeline.winningTemplate;
              return (
                <div
                  key={row}
                  className="grid grid-cols-[66px_repeat(64,minmax(0,1fr))] gap-0 items-center"
                >
                  <button
                    type="button"
                    onClick={() => setSelected((prev) => ({ t: row, f: prev.f }))}
                    className={`text-[10px] font-mono tabular-nums text-left pr-2 h-3 flex items-center justify-between whitespace-nowrap ${
                      isWin ? 'text-[#1D4ED8] font-bold' : 'text-[#64748B]'
                    }`}
                  >
                    <span>#{String(row).padStart(2, '0')}</span>
                    <span className={isWin ? 'text-[#1D4ED8]' : 'text-[#0F172A]'}>{rm.letter}</span>
                  </button>
                  {Array.from({ length: NUM_LETTER_FEATURES }, (_, col) => {
                    const val =
                      viewMode === 'weights'
                        ? LETTER_WEIGHTS[row][col]
                        : pipeline.contributions[row][col];
                    const absMax =
                      viewMode === 'weights' ? LETTER_WEIGHT_ABS_MAX : contribAbsMax;
                    const isSel = row === t && col === f;
                    const rowGap = col > 0 && col % 16 === 0 ? 'ml-1' : '';
                    return (
                      <button
                        key={col}
                        type="button"
                        onClick={() => setSelected({ t: row, f: col })}
                        onMouseEnter={() => setSelected({ t: row, f: col })}
                        style={{ backgroundColor: cellColor(val, absMax) }}
                        className={`h-3 w-full ${rowGap} ${
                          isSel ? 'ring-2 ring-[#0F172A] z-10 relative' : ''
                        }`}
                        aria-label={`Template ${row} (${rm.letter}), feature ${col}: ${val.toExponential(2)}`}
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
            <div className="text-[#64748B]">Template → Letter</div>
            <div className="font-mono tabular-nums text-[#0F172A] text-sm font-medium mt-0.5">
              #{t} → {meta.letter} ({meta.slotCount}× slot)
            </div>
            <div className="text-[#64748B] font-mono mt-0.5">
              (16×{t} + 3) % 73 % 26 = {meta.labelIdx}
            </div>
          </div>

          <div>
            <div className="text-[#64748B]">Source char &amp; power</div>
            <div className="font-mono tabular-nums text-[#0F172A] text-sm font-medium mt-0.5">
              &apos;{ch}&apos; (ord {codePt})<sup>{exp}</sup>
            </div>
            <div className="text-[#64748B] font-mono mt-0.5">
              char[{charIdx}] · f[{f}] (r{f >> 4}, c{(f >> 2) & 3}, d{f & 3})
            </div>
          </div>

          <div>
            <div className="text-[#64748B]">Signed int64 wrap</div>
            <div className="font-mono tabular-nums text-[#0F172A] text-sm font-medium mt-0.5 break-all">
              {bigVal.toString()}
            </div>
            <div className="text-[#64748B] font-mono mt-0.5">
              BigInt.asIntN(64, ...)
            </div>
          </div>

          <div>
            <div className="text-[#64748B]">Live contribution</div>
            <div className="font-mono tabular-nums text-[#0F172A] text-sm font-medium mt-0.5">
              {termVal >= 0 ? '+' : ''}
              {(termVal / 1e20).toFixed(3)} × 10²⁰
            </div>
            <div className="text-[#64748B] font-mono mt-0.5">
              f[{f}] = {featVal.toFixed(1)}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
