import React, { useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import {
  FtlcModelId,
  ORIGINAL_JOINTSPIN_C,
  ORIGINAL_STROKE_C,
  STANDALONE_JOINTSPIN_JS,
  STANDALONE_STROKE_JS,
} from '../lib/ftlcModels';

interface CodeComparisonProps {
  model: FtlcModelId;
}

type TabKey = 'js' | 'c' | 'mapping';

const MAPPING_ROWS: { cCode: string; jsCode: string; note: string }[] = [
  {
    cCode: 'm, X, Y, Q, R moments',
    jsCode: 'slant = 0.75*(m*Q - X*Y)/(m*R - Y*Y)',
    note: 'Estimates digit skew from pixel covariance and shears both gy and horizontal bin positions.',
  },
  {
    cCode: 'F(i, 755) R += p[i]',
    jsCode: 'for (i = 754; i > 28; i--) cumR += p[i]',
    note: 'Counts downward so 10·R/m yields cumulative mass from bottom to top for vertical band alignment.',
  },
  {
    cCode: 'fmax(0, x·cos+y·sin-.6·hypot)',
    jsCode: 'Math.max(0, gx*cos + gy*sin - 0.6*mag)',
    note: 'Soft directional stroke cone (~53° half-angle) firing when gradient aligns with angle k·0.7854 + 0.1.',
  },
  {
    cCode: 'F(j, 3) r = r*256 + *s++',
    jsCode: 'base-256 (Upright) / base-97 (Quarter-Turn)',
    note: 'Unpacks each bin’s 32-bit LCG seed and per-bin scale (s[-3]-31 or s[-2]-31) from printable ASCII.',
  },
  {
    cCode: '(int)(r *= 1664525)',
    jsCode: 'r = Math.imul(r, 1664525) >>> 0; w = r | 0',
    note: 'Exact 32-bit unsigned multiply wrap cast to signed int32 generates all 10 class weights per bin.',
  },
  {
    cCode: 'p[1055 + x*32 - y] = p[i]',
    jsCode: 'next[x*32 + (31 - y)] = current[i]',
    note: 'Quarter-Turn builds the 90° CW rotated 32×32 tile during the moment pass across all 4 orientations.',
  },
  {
    cCode: 'return 9 - d',
    jsCode: 'argmax mapped to digit 0..9',
    note: 'Both C programs score digits in reverse order (d=0 is 9, d=9 is 0) and return the highest score.',
  },
];

export const CodeComparison: React.FC<CodeComparisonProps> = ({ model }) => {
  const [tab, setTab] = useState<TabKey>('js');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const cSource = model === 'stroke' ? ORIGINAL_STROKE_C : ORIGINAL_JOINTSPIN_C;
  const jsSource = model === 'stroke' ? STANDALONE_STROKE_JS : STANDALONE_JOINTSPIN_JS;
  const modelTitle = model === 'stroke' ? 'Upright (992 B · 99.12%)' : 'Quarter-Turn (975 B · 96.41%)';

  const copyText = async (text: string, id: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 1800);
    } catch {
      // Clipboard blocked fallback
    }
  };

  const handleDownload = () => {
    const content = tab === 'c' ? cSource : jsSource;
    const ext = tab === 'c' ? 'c' : 'js';
    const name = model === 'stroke' ? `ftlc-upright.${ext}` : `ftlc-quarter-turn.${ext}`;
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = name;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section id="code" className="py-14 border-t border-[#E2E8F0]">
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-6">
        <div>
          <h2 className="text-2xl md:text-[28px] font-semibold tracking-tight text-[#0F172A]">
            C23 Source &amp; JavaScript Port
          </h2>
          <p className="text-sm text-[#475569] mt-1 max-w-2xl">
            Showing <strong className="font-medium text-[#0F172A]">{modelTitle}</strong> from{' '}
            <code className="font-mono text-[13px] text-[#0F172A]">catethos/ftlc-mnist</code>. Switch the model toggle at top to inspect the other classifier.
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-[#E2E8F0]/60 rounded-lg w-fit shrink-0">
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
            onClick={() => setTab('c')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              tab === 'c'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            Original C23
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

      {tab !== 'mapping' ? (
        <div
          className={`rounded-lg overflow-hidden border ${
            tab === 'c'
              ? 'bg-[#0F172A] text-[#F8FAFC] border-[#1E293B]'
              : 'bg-white text-[#0F172A] border-[#E2E8F0]'
          }`}
        >
          <div
            className={`flex items-center justify-between gap-3 px-4 py-2.5 border-b text-xs ${
              tab === 'c'
                ? 'border-[#1E293B] text-[#94A3B8]'
                : 'border-[#E2E8F0] bg-[#F8FAFC] text-[#475569]'
            }`}
          >
            <span className="font-mono truncate">
              {tab === 'c'
                ? model === 'stroke'
                  ? 'outputs/TinyMNIST/stroke/classifier.c · 992 bytes'
                  : 'outputs/TinyMNIST/jointspin/classifier.c · 975 bytes'
                : model === 'stroke'
                ? 'ftlc-upright.js · Zero dependencies'
                : 'ftlc-quarter-turn.js · Zero dependencies'}
            </span>
            <div className="flex items-center gap-3 shrink-0">
              <button
                type="button"
                onClick={handleDownload}
                className={`inline-flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 ${
                  tab === 'c' ? 'text-[#CBD5E1] hover:text-white' : 'text-[#334155] hover:text-[#0F172A]'
                }`}
              >
                <Download className="w-3.5 h-3.5" />
                Download
              </button>
              <button
                type="button"
                onClick={() => copyText(tab === 'c' ? cSource : jsSource, tab)}
                className={`inline-flex items-center gap-1.5 font-medium transition-colors whitespace-nowrap shrink-0 ${
                  tab === 'c' ? 'text-[#93C5FD] hover:text-white' : 'text-[#1D4ED8] hover:text-[#1E3A8A]'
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
          <pre className="p-4 text-xs font-mono leading-relaxed overflow-x-auto max-h-[480px]">
            <code>{tab === 'c' ? cSource : jsSource}</code>
          </pre>
        </div>
      ) : (
        <div className="bg-white border border-[#E2E8F0] rounded-lg overflow-x-auto">
          <table className="w-full text-left border-collapse min-w-[680px]">
            <thead>
              <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-xs font-medium text-[#475569]">
                <th className="py-3 px-4 w-[26%]">C23 Expression</th>
                <th className="py-3 px-4 w-[32%]">JavaScript Equivalent</th>
                <th className="py-3 px-4">Role in Classifier</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0] text-xs">
              {MAPPING_ROWS.map((row) => (
                <tr key={row.cCode} className="hover:bg-[#F8FAFC]/60">
                  <td className="py-3 px-4 font-mono text-[#0F172A] whitespace-nowrap">
                    {row.cCode}
                  </td>
                  <td className="py-3 px-4 font-mono text-[#1D4ED8] whitespace-nowrap">
                    {row.jsCode}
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
