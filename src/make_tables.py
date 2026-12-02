"""Write the report's primary table directly from its numerical analysis."""
import json
import sys
from pathlib import Path


def build(summary):
    lines = [r'\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}',
             r'\caption{Single-request performance pooled over prompts, output caps and timing repetitions. Speed is the paired end-to-end speedup. Decode is streamed tokens per second after the first token. Memory is peak sampled device usage in GiB.}',
             r'\label{tab:main}',
             r'\begin{tabular}{lrrrr}\toprule',
             r'Mode & Speed & Decode & TTFT (ms) & Memory \\ \midrule']
    for k,row in summary['overall'].items():
        label='Target only' if k=='0' else '$K='+k+'$'
        mem=max(summary['peak_mib'][k])/1024
        lines.append(f"{label} & {row['speed']:.2f} & {row['decode_tps']:.1f} & "
                     f"{row['median_ttft_ms']:.1f} & {mem:.2f} " + r'\\')
    lines += [r'\bottomrule\end{tabular}\end{table}']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    Path(sys.argv[2]).write_text(build(json.loads(Path(sys.argv[1]).read_text())))
