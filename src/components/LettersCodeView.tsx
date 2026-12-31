import React, { useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import {
  ORIGINAL_LETTERS_PYTHON,
  STANDALONE_LETTERS_JS,
} from '../lib/lettersModel';

type TabKey = 'js' | 'python' | 'explain';

const EXPLAIN_ROWS: { line: string; math: string; explanation: string }[] = [
  {
    line: '#coding:850',
    math: '1 byte / glyph (328 B)',
    explanation:
      'Declares IBM Code Page 850 so high-byte symbols like ▒, ╣, and ‗ fit in 1 byte each in the 650-byte file; Python decodes them to Unicode before map(ord, ...).',
  },
  {
    line: 'i=c_[-14:14]',
    math: 'i ∈ {−14, …, 13}, shape (28,1)',
    explanation:
      'Builds a centered row-coordinate column vector. Its transpose i.T supplies the matching column-coordinate row vector.',
  },
  {
    line: 'm=lambda u:sum(u*X)/sum(X)',
    math: 'E_X[u]',
    explanation:
      'Intensity-weighted mean of any 28×28 coordinate grid u under image ink X.',
  },
  {
    line: 'k=m(i*i.T)/m(i*i)',
    math: 'k = Cov(r,c) / Var(r)',
    explanation:
      'Estimates italic slant directly as the linear regression slope of column on row—omitting mean subtraction since EMNIST letters are pre-centered.',
  },
  {
    line: 'b=lambda u:exp(-1.5*(u/5-m(u)/6+1.5-t)**2)',
    math: '4 Gaussian spatial kernels',
    explanation:
      'Softly assigns every pixel to 4 overlapping bins (t = 0,1,2,3) along row (u = i) and deskewed column (u = i.T − k·i), shifting slightly by m(u)/6.',
  },
  {
    line: 'y,x=gradient(X); z=y+x*(k-1j)',
    math: 'z = (y + kx) − ix',
    explanation:
      'Packs deskewed vertical gradient (real) and negated horizontal gradient (imag) into one complex field z.',
  },
  {
    line: '(-z*z*1j**t).real.clip(0)**.6',
    math: '4 undirected edge axes',
    explanation:
      'Squaring z doubles edge angles so opposite sides of a stroke (+θ and θ+π) reinforce each other. Multiplying by 1, i, −1, −i picks |, /, —, and \\ strokes, clipped and power-compressed (** 0.6).',
  },
  {
    line: "einsum('cij,aij,bij',...) **.7",
    math: '(4, 4, 4) → 64 features',
    explanation:
      'No output subscript sorts indices alphabetically (a, b, c): 4 row bins × 4 col bins × 4 orientations, summed over all pixels (i, j) and compressed with (** 0.7).',
  },
  {
    line: '[*map(ord,"...")]**c_[12:20]',
    math: '41 × 64 signed int64',
    explanation:
      'Raises 328 code points to powers 12..19; silent signed 64-bit integer overflow turns them into 2,624 pseudo-random template weights reshaped into (41, 64).',
  },
  {
    line: '(argmax(...)*16+3)%73%26',
    math: '41 templates → 26 letters',
    explanation:
      'Maps all 41 templates onto 0..25 (A–Z) with every letter covered at least once and 15 letters receiving two template slots (e.g. uppercase & lowercase shapes).',
  },
];

export const LettersCodeView: React.FC = () => {
  const [tab, setTab] = useState<TabKey>('explain');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const copyText = async (text: string, id: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((c) => (c === id ? null : c)), 1800);
    } catch {
      // Clipboard blocked fallback
    }
  };

  const handleDownload = () => {
    const isPy = tab === 'python';
    const content = isPy ? ORIGINAL_LETTERS_PYTHON : STANDALONE_LETTERS_JS;
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = isPy ? 'letters-650b.py' : 'letters-650b.js';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section id="code" className="py-14 border-t border-[#E2E8F0]">
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-6">
        <div>
          <h2 className="text-2xl md:text-[28px] font-semibold tracking-tight text-[#0F172A]">
            Algorithm Breakdown &amp; Source
          </h2>
          <p className="text-sm text-[#475569] mt-1 max-w-2xl">
            Every line of the 650-byte{' '}
            <a
              href="https://650bytes.pages.dev/"
              target="_blank"
              rel="noreferrer"
              className="text-[#1D4ED8] hover:underline underline-offset-2"
            >
              650bytes.pages.dev
            </a>{' '}
            classifier explained alongside its verbatim Python source and zero-dependency JavaScript port.
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-[#E2E8F0]/60 rounded-lg w-fit shrink-0">
          <button
            type="button"
            onClick={() => setTab('explain')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              tab === 'explain'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            Algorithm
          </button>
          <button
            type="button"
            onClick={() => setTab('js')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              tab === 'js'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            JavaScript Port
          </button>
          <button
            type="button"
            onClick={() => setTab('python')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              tab === 'python'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            Original Python
          </button>
        </div>
      </div>

      {tab === 'explain' ? (
        <div className="bg-white border border-[#E2E8F0] rounded-lg overflow-x-auto">
          <table className="w-full text-left border-collapse min-w-[700px]">
            <thead>
              <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-xs font-medium text-[#475569]">
                <th className="py-3 px-4 w-[30%]">Python Expression</th>
                <th className="py-3 px-4 w-[22%]">Quantity / Shape</th>
                <th className="py-3 px-4">How It Works</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0] text-xs">
              {EXPLAIN_ROWS.map((row) => (
                <tr key={row.line} className="hover:bg-[#F8FAFC]/60">
                  <td className="py-3 px-4 font-mono text-[#0F172A] break-all">
                    {row.line}
                  </td>
                  <td className="py-3 px-4 font-mono text-[#1D4ED8] whitespace-nowrap">
                    {row.math}
                  </td>
                  <td className="py-3 px-4 text-[#475569] leading-relaxed">
                    {row.explanation}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div
          className={`rounded-lg overflow-hidden border ${
            tab === 'python'
              ? 'bg-[#0F172A] text-[#F8FAFC] border-[#1E293B]'
              : 'bg-white text-[#0F172A] border-[#E2E8F0]'
          }`}
        >
          <div
            className={`flex items-center justify-between gap-3 px-4 py-2.5 border-b text-xs ${
              tab === 'python'
                ? 'border-[#1E293B] text-[#94A3B8]'
                : 'border-[#E2E8F0] bg-[#F8FAFC] text-[#475569]'
            }`}
          >
            <span className="font-mono truncate">
              {tab === 'python'
                ? 'letters.py · #coding:850 · 650 bytes · 89.87% EMNIST Letters'
                : 'letters-650b.js · Zero dependencies · ES2022 BigInt'}
            </span>
            <div className="flex items-center gap-3 shrink-0">
              <button
                type="button"
                onClick={handleDownload}
                className={`inline-flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 ${
                  tab === 'python' ? 'text-[#CBD5E1] hover:text-white' : 'text-[#334155] hover:text-[#0F172A]'
                }`}
              >
                <Download className="w-3.5 h-3.5" />
                Download
              </button>
              <button
                type="button"
                onClick={() =>
                  copyText(tab === 'python' ? ORIGINAL_LETTERS_PYTHON : STANDALONE_LETTERS_JS, tab)
                }
                className={`inline-flex items-center gap-1.5 font-medium transition-colors whitespace-nowrap shrink-0 ${
                  tab === 'python' ? 'text-[#93C5FD] hover:text-white' : 'text-[#1D4ED8] hover:text-[#1E3A8A]'
                }`}
              >
                {copiedId === tab ? (
                  <>
                    <Check className="w-3.5 h-3.5" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    Copy
                  </>
                )}
              </button>
            </div>
          </div>
          <pre className="p-4 text-xs font-mono leading-relaxed overflow-x-auto max-h-[480px] whitespace-pre-wrap break-all">
            <code>{tab === 'python' ? ORIGINAL_LETTERS_PYTHON : STANDALONE_LETTERS_JS}</code>
          </pre>
        </div>
      )}
    </section>
  );
};
