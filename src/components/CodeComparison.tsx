import React, { useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import {
  ORIGINAL_PYTHON,
  STANDALONE_JS_COMPACT,
  STANDALONE_JS_READABLE,
} from '../lib/classifier';

type TabKey = 'readable' | 'compact' | 'mapping';

const MAPPING_ROWS: { python: string; js: string; note: string }[] = [
  {
    python: 'd=gradient',
    js: 'gradient1D(get, set, n)',
    note: 'Central differences inside, first-order forward/backward at edges (edge_order=1).',
  },
  {
    python: 'd(d(X))',
    js: 'H[0..2][0..1] (shape 3×2×28×28)',
    note: 'NumPy stacks [dX/dr, dX/dc] into a 3D array (2, 28, 28) and differentiates all 3 axes.',
  },
  {
    python: 'X*d(d(X))',
    js: 'X[i] * H[i0][i1][i]',
    note: 'Trailing-axis broadcast multiplies every (28, 28) slice elementwise by X.',
  },
  {
    python: 'fft.irfftn(...)',
    js: 'ifft(axes 2,1,0) → irfft(axis 3)',
    note: 'Default s[-1] = 2*(28−1) = 54. Takes Re(z[0]) and Re(z[27]) in backward c2r transform.',
  },
  {
    python: '.T[:,:3].flat[:57]',
    js: 'Z[m%3][⌊m/3⌋%2][⌊m/6⌋%3][⌊m/18⌋]',
    note: 'Reversing axes gives (54, 28, 2, 3); only rows 0..2 and cols 0..3 are ever read.',
  },
  {
    python: '[*b"..."]**c_[11:21]',
    js: 'BigInt.asIntN(64, byte ** exp)',
    note: 'Matches NumPy’s silent signed 64-bit integer overflow; promoted to float64 for @.',
  },
  {
    python: 'argmin(W @ f)',
    js: 'scores.indexOf(Math.min(...scores))',
    note: 'Selects the lowest dot product (not highest) across digits 0 through 9.',
  },
];

export const CodeComparison: React.FC = () => {
  const [tab, setTab] = useState<TabKey>('readable');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const activeCode =
    tab === 'readable' ? STANDALONE_JS_READABLE : STANDALONE_JS_COMPACT;

  const copyText = async (text: string, id: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 1800);
    } catch {
      // Clipboard blocked in sandbox fallback: silent no-op
    }
  };

  const handleDownload = () => {
    const blob = new Blob([activeCode], { type: 'text/javascript;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download =
      tab === 'compact' ? 'digit-classifier-compact.js' : 'digit-classifier.js';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section id="translation" className="py-14 border-t border-[#E2E8F0]">
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-6">
        <div>
          <h2 className="text-2xl md:text-[28px] font-semibold tracking-tight text-[#0F172A]">
            Python to JavaScript Translation
          </h2>
          <p className="text-sm text-[#475569] mt-1 max-w-2xl">
            Zero external dependencies. Copy or download the standalone script and run it in any browser or Node.js runtime.
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-[#E2E8F0]/60 rounded-lg w-fit shrink-0">
          <button
            type="button"
            onClick={() => setTab('readable')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              tab === 'readable'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            Readable JS
          </button>
          <button
            type="button"
            onClick={() => setTab('compact')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              tab === 'compact'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            Compact JS
          </button>
          <button
            type="button"
            onClick={() => setTab('mapping')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              tab === 'mapping'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            Mapping Table
          </button>
        </div>
      </div>

      {/* Original 154-byte Python Banner */}
      <div className="bg-[#0F172A] text-[#E2E8F0] rounded-lg overflow-hidden mb-5">
        <div className="flex items-center justify-between px-4 py-2.5 border-b border-[#1E293B] text-xs">
          <span className="font-mono text-[#94A3B8]">Original Python · NumPy · 154 bytes</span>
          <button
            type="button"
            onClick={() => copyText(ORIGINAL_PYTHON, 'python')}
            className="inline-flex items-center gap-1.5 text-[#CBD5E1] hover:text-white transition-colors whitespace-nowrap shrink-0"
          >
            {copiedId === 'python' ? (
              <>
                <Check className="w-3.5 h-3.5" />
                Copied
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                Copy Python
              </>
            )}
          </button>
        </div>
        <pre className="p-4 text-xs sm:text-[13px] font-mono leading-relaxed overflow-x-auto text-[#F8FAFC]">
          <code>{ORIGINAL_PYTHON}</code>
        </pre>
      </div>

      {/* Translated JS or Mapping Table */}
      {tab !== 'mapping' ? (
        <div className="bg-white border border-[#E2E8F0] rounded-lg overflow-hidden">
          <div className="flex items-center justify-between gap-3 px-4 py-2.5 border-b border-[#E2E8F0] bg-[#F8FAFC] text-xs">
            <span className="font-mono text-[#475569] truncate">
              {tab === 'readable'
                ? 'digit-classifier.js · Zero dependencies · ES2022 BigInt'
                : 'digit-classifier-compact.js · Condensed pure JS'}
            </span>
            <div className="flex items-center gap-3 shrink-0">
              <button
                type="button"
                onClick={handleDownload}
                className="inline-flex items-center gap-1.5 text-[#334155] hover:text-[#0F172A] transition-colors whitespace-nowrap shrink-0"
              >
                <Download className="w-3.5 h-3.5" />
                Download .js
              </button>
              <button
                type="button"
                onClick={() => copyText(activeCode, tab)}
                className="inline-flex items-center gap-1.5 text-[#1D4ED8] hover:text-[#1E3A8A] font-medium transition-colors whitespace-nowrap shrink-0"
              >
                {copiedId === tab ? (
                  <>
                    <Check className="w-3.5 h-3.5" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    Copy JS
                  </>
                )}
              </button>
            </div>
          </div>
          <pre className="p-4 text-xs font-mono leading-relaxed overflow-x-auto text-[#0F172A] max-h-[480px]">
            <code>{activeCode}</code>
          </pre>
        </div>
      ) : (
        <div className="bg-white border border-[#E2E8F0] rounded-lg overflow-x-auto">
          <table className="w-full text-left border-collapse min-w-[680px]">
            <thead>
              <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-xs font-medium text-[#475569]">
                <th className="py-3 px-4 w-[24%]">NumPy Expression</th>
                <th className="py-3 px-4 w-[32%]">JavaScript Equivalent</th>
                <th className="py-3 px-4">Why It Matters</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0] text-xs">
              {MAPPING_ROWS.map((row) => (
                <tr key={row.python} className="hover:bg-[#F8FAFC]/60">
                  <td className="py-3 px-4 font-mono text-[#0F172A] whitespace-nowrap">
                    {row.python}
                  </td>
                  <td className="py-3 px-4 font-mono text-[#1D4ED8] whitespace-nowrap">
                    {row.js}
                  </td>
                  <td className="py-3 px-4 text-[#475569] leading-relaxed">
                    {row.note}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
