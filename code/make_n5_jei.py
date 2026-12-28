# -*- coding: utf-8 -*-
"""Build the SPIE (spieman) JEI package for paper 5 (illumination shift) from manuscript_v1.md.

Outputs in ./submission_JEI/: paper.tex, paper.pdf, cover_letter.tex, cover_letter.pdf,
figures/, spieman.cls + style files, abstract_plain.txt, keywords_plain.txt.
Run:  python make_n5_jei.py
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "submission_JEI"
B_DIR = Path(r"F:/WorkbuddyGZQ/论文/论文B—安静失效—PAA/submission_JEI")
FIG_SRC = HERE / "figures_paper5"
TEX = r"C:/texlive/2026/bin/windows/pdflatex.exe"

TITLE = ("Illumination shift breaks the threshold: false-alarm operating points of anomaly detectors "
         "on MVTec AD 2")
AUTHOR_AFFIL = ("School of Integrated Circuits and Information Engineering, Guangdong Polytechnic Normal "
                "University, No. 155 Huanzhen West Road, Jianggao Town, Baiyun District, Guangzhou 510450, China")
EMAIL = "zhaojianfei@stu.gpnu.edu.cn"


# ---------------------------------------------------------------- inline conversion
def esc(t):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
                 ("$", r"\$")):
        t = t.replace(a, b)
    return t


def inline(text, refs=True, xrefs=False):
    t = text.strip()
    t = t.replace("`", "")
    t = t.replace("shift_*", "\x04")
    # protect markdown bold / italic markers
    t = t.replace("**", "\x01").replace("*", "\x02")
    t = esc(t)
    t = t.replace("×", r"$\times$").replace("±", r"$\pm$").replace("→", r"$\to$")
    t = t.replace("≥", r"$\ge$").replace("≤", r"$\le$").replace("−", r"$-$").replace("∈", r"$\in$")
    t = t.replace("λ", r"$\lambda$").replace("·", r"$\cdot$").replace("≈", r"$\approx$")
    t = t.replace(" > ", " $>$ ").replace(" < ", " $<$ ")
    t = t.replace("§", r"\S ").replace("’", "'").replace("“", "``").replace("”", "''")
    t = t.replace("–", "--").replace("—", "---")
    t = re.sub(r'"([^"]+)"', r"``\1''", t)
    for a, b in (("č", r"\v{c}"), ("ž", r"\v{z}"), ("ö", r'\"{o}'), ("á", r"\'{a}"), ("Č", r"\v{C}"),
                 ("è", r"\`{e}")):
        t = t.replace(a, b)
    # bold \x01...\x01
    t = re.sub(r"\x01(.+?)\x01", r"\\textbf{\1}", t)
    # italics \x02...\x02
    t = re.sub(r"\x02([^\x02]+?)\x02", r"\\emph{\1}", t)
    t = t.replace("\x04", r"shift\_*")
    if refs:
        def cite(m):
            inside = m.group(1)
            ids = []
            for part in inside.split(","):
                part = part.strip()
                mm = re.match(r"^(\d+)\s*[–\-]\s*(\d+)$", part)
                if mm:
                    ids += ["ref%d" % k for k in range(int(mm.group(1)), int(mm.group(2)) + 1)]
                elif part.isdigit():
                    ids.append("ref%d" % int(part))
            return "~\\cite{%s}" % ",".join(ids) if ids else m.group(0)
        t = re.sub(r"\[(\d+(?:\s*[–\-]\s*\d+)?(?:\s*,\s*\d+(?:\s*[–\-]\s*\d+)?)*)\]", cite, t)
    if xrefs:
        t = re.sub(r"\bTable (\d)\b", lambda m: r"Table~\ref{tab:%s}" % m.group(1), t)
        t = re.sub(r"\bFigure (\d)\b", lambda m: r"Fig.~\ref{fig:%s}" % m.group(1), t)
    return t


def grid_rows(block):
    rows = []
    for ln in block.strip().split("\n"):
        if not ln.strip():
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "-") for c in cells):
            continue
        rows.append(cells)
    return rows


def cell_tex(c):
    c2 = c.replace(">", "\x05").replace("<", "\x06")
    t = inline(c2, refs=False)
    return t.replace("\x05", "$>$").replace("\x06", "$<$")


def table_env(cap_md, rows_md, label, size="footnotesize", colsep="4pt", two_line=False):
    rows = grid_rows(rows_md)
    n = len(rows[0])
    cap = re.sub(r"^\*\*Table \d+\.\*\*\s*", "", cap_md).strip()
    cap = inline(cap, refs=False)

    def body_cell(c):
        if two_line and "; " in c:
            parts = [cell_tex(x) for x in c.split("; ")]
            return r"\begin{tabular}[t]{@{}l@{}}" + r"\\".join(parts) + r"\end{tabular}"
        return cell_tex(c)

    lines = [r"\begin{table}[htbp]", r"\centering", "\\" + size,
             r"\setlength{\tabcolsep}{%s}" % colsep,
             r"\caption{%s}\label{%s}" % (cap, label),
             r"\begin{tabular}{@{}l%s@{}}" % ("c" * (n - 1)),
             r"\toprule",
             " & ".join(cell_tex(c) for c in rows[0]) + r" \\",
             r"\midrule"]
    for r in rows[1:]:
        lines.append(" & ".join(body_cell(c) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def figure_env(fname, cap, label, width=r"\textwidth"):
    cap = re.sub(r"^\*\*Figure \d+\.\*\*\s*", "", cap).strip()
    cap = re.sub(r"\s*Source:.*$", "", cap)
    lines = [r"\begin{figure}[htbp]", r"\centering",
             r"\includegraphics[width=%s]{%s}" % (width, fname),
             r"\caption{%s}\label{%s}" % (inline(cap, refs=False), label), r"\end{figure}"]
    return "\n".join(lines)


def main():
    keep = {}
    if OUT.exists():
        for p in OUT.glob("README*"):
            keep[p.name] = p.read_bytes()
        shutil.rmtree(OUT)
    (OUT / "figures").mkdir(parents=True)
    for k, v in keep.items():
        (OUT / k).write_bytes(v)
    for f in ("Fig1_operating_points.pdf", "Fig2_shape_shift.pdf", "Fig3_lambda_trigger.pdf"):
        shutil.copy2(FIG_SRC / f, OUT / "figures" / f)
    for sty in ("spieman.cls", "authblk.sty", "cite.sty", "lineno.sty", "setspace.sty", "tocloft.sty"):
        shutil.copy2(B_DIR / sty, OUT / sty)

    md = (HERE / "manuscript_v1.md").read_text(encoding="utf-8")
    md = md.replace("\r\n", "\n")
    md = re.sub(r"^> \*\*Draft.*?\n", "", md, flags=re.S)

    m = re.search(r"## Abstract\n\n(.+?)\n\n\*\*Keywords:\*\*\s*(.+?)\n", md, re.S)
    abstract, keywords = m.group(1).strip(), m.group(2).strip()
    md = md[:m.start()] + md[m.end():]

    refs_block = md.split("## References", 1)[1].strip()
    ref_items = []
    for para in re.split(r"\n\s*\n", refs_block):
        mm = re.match(r"\[(\d+)\]\s*(.+)$", para.strip(), re.S)
        if mm:
            ref_items.append((int(mm.group(1)), " ".join(mm.group(2).split())))
    refs_block_latex = "\n\n".join(r"\bibitem{ref%d} %s" % (n, inline(t, refs=False)) for n, t in ref_items)

    figs_sec = md.split("## Figures", 1)[1].split("## Tables", 1)[0]
    fcaps = dict(re.findall(r"\*\*Figure (\d)\.\*\*\s*(.+)", figs_sec))

    sec_part = md.split("## 1 Introduction", 1)[1].split("## Figures", 1)[0]
    tables_part = md.split("## Tables", 1)[1].split("## Data and code availability", 1)[0]
    tail = md.split("## Data and code availability", 1)[1]
    # order in the md: Data -> Disclosures -> Funding -> References
    data_part = tail.split("## Disclosures", 1)[0].strip()
    discl_part = tail.split("## Disclosures", 1)[1].split("## Funding", 1)[0].strip()
    fund_part = tail.split("## Funding", 1)[1].split("## References", 1)[0].strip()

    # ---------- body sections ----------
    labels6 = {"1": "sec:intro", "2": "sec:rel", "3": "sec:data", "4": "sec:res", "5": "sec:disc", "6": "sec:concl"}
    blocks = [b.strip("\n") for b in re.split(r"\n\s*\n", sec_part) if b.strip()]
    out = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if b.startswith("## "):
            head = b[3:].strip()
            m1 = re.match(r"^(\d+)\.?\s+(.+)$", head)
            num, name = m1.group(1), m1.group(2)
            if num == "5":
                out.append("@FIGURES@")
            out.append("\\section{%s}\\label{%s}" % (inline(name, refs=False), labels6[num]))
            i += 1
            continue
        if b.startswith("### "):
            head = b[4:].strip()
            m1 = re.match(r"^(\d+)\.(\d+)\s+(.+)$", head)
            key = "%s.%s" % (m1.group(1), m1.group(2))
            h3 = inline(m1.group(3), refs=False).replace("$\\lambda$", r"\texorpdfstring{$\lambda$}{lambda}")
            out.append("\\subsection{%s}\\label{sec:%s}" % (h3, key.replace(".", "")))
            i += 1
            continue
        if b.strip() in ("---", "***", "___"):
            i += 1
            continue
        if b.lstrip().startswith("- "):
            items = []
            while i < len(blocks) and blocks[i].lstrip().startswith("- "):
                for ln in blocks[i].split("\n"):
                    ln = ln.strip()
                    if ln.startswith("- "):
                        items.append("\\item %s" % inline(ln[2:], xrefs=True))
                i += 1
            out.append("\\begin{itemize}\n" + "\n".join(items) + "\n\\end{itemize}")
            continue
        if re.match(r"^\*\*[A-Z][^*]+\.\*\*", b):
            mm = re.match(r"^\*\*([^*]+)\*\*\s*(.*)$", b, re.S)
            head, rest = mm.group(1), mm.group(2)
            out.append(r"\paragraph{%s} %s" % (inline(head, refs=False), inline(rest, xrefs=True)))
            i += 1
            continue
        out.append(inline(b, xrefs=True))
        i += 1

    fig1 = figure_env("Fig1_operating_points.pdf", fcaps.get("1", ""), "fig:1")
    fig2 = figure_env("Fig2_shape_shift.pdf", fcaps.get("2", ""), "fig:2")
    fig3 = figure_env("Fig3_lambda_trigger.pdf", fcaps.get("3", ""), "fig:3")
    final_blocks = []
    for o in out:
        if o == "@FIGURES@":
            final_blocks += [fig1, fig2, fig3]
        else:
            final_blocks.append(o)
    body_tex = "\\section{Introduction}\\label{sec:intro}\n\n" + "\n\n".join(final_blocks)

    # ---------- tables ----------
    tblocks = [b.strip("\n") for b in re.split(r"\n\s*\n", tables_part) if b.strip()]
    tab_tex = []
    k = 0
    while k < len(tblocks):
        if tblocks[k].startswith("**Table"):
            cap_md = tblocks[k]
            rows_md = tblocks[k + 1]
            num = re.match(r"^\*\*Table (\d+)\.", cap_md).group(1)
            size = "footnotesize" if num in ("1", "3", "4") else "footnotesize"
            colsep = "3pt" if num in ("1", "3", "5") else "5pt"
            tab_tex.append(table_env(cap_md, rows_md, "tab:%s" % num, size=size, colsep=colsep,
                                     two_line=(num == "5")))
            k += 2
            continue
        k += 1

    tex = r"""%% Journal of Electronic Imaging submission (SPIE spieman.cls)
%% Generated from manuscript_v1.md by make_n5_jei.py
\documentclass[12pt]{spieman}
\usepackage{amsmath,amsfonts,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{url}
\usepackage{setspace}
\usepackage{tocloft}
\usepackage{lineno}
\linenumbers
\graphicspath{{figures/}}
\setlength{\emergencystretch}{1.5em}

\title{%(title)s}

\author[a]{Jianfei Zhao}

\affil[a]{%(affil)s}

\renewcommand{\cftdotsep}{\cftnodots}
\cftpagenumbersoff{figure}
\cftpagenumbersoff{table}

\begin{document}
\maketitle

\begin{abstract}
%(abstract)s
\end{abstract}

\keywords{%(keywords)s}

{\noindent\footnotesize*Jianfei Zhao, \linkable{%(email)s}}

\begin{spacing}{2}

%(body)s

%(tables)s

\section*{Disclosures}

%(disclosures)s

\section*{Data and code availability}

%(data)s

\section*{Funding}

%(funding)s

\begin{thebibliography}{99}

%(refs)s

\end{thebibliography}

\section*{Biography}

{\sloppy
Jianfei Zhao is an undergraduate student at the School of Integrated Circuits and Information Engineering, Guangdong Polytechnic Normal University. His research interests include deep learning and machine vision, with an emphasis on how visual inspection systems behave outside the laboratory: lightweight defect detectors, evaluation protocols for detection benchmarks, and calibration of anomaly detectors under changing imaging conditions. He can be contacted at \mbox{%(email)s}.\par}

\end{spacing}

\end{document}
""" % dict(title=esc(TITLE), affil=esc(AUTHOR_AFFIL), abstract=inline(abstract, refs=False),
           keywords=esc(keywords), email=EMAIL, body=body_tex, tables="\n\n".join(tab_tex),
           disclosures=inline(discl_part, refs=False), data=inline(data_part, refs=False),
           funding=inline(fund_part, refs=False), refs=refs_block_latex)
    (OUT / "paper.tex").write_text(tex, encoding="utf-8")

    cover = r"""%% Cover letter — Journal of Electronic Imaging (SPIE)
\documentclass[10pt,a4paper]{letter}
\usepackage[margin=2cm]{geometry}
\usepackage{url}
\signature{Jianfei Zhao}
\address{School of Integrated Circuits and Information Engineering\\
Guangdong Polytechnic Normal University\\
Guangzhou 510450, Guangdong, China\\
\url{zhaojianfei@stu.gpnu.edu.cn}}

\begin{document}

\begin{letter}{The Editor-in-Chief\\Journal of Electronic Imaging\\SPIE and IS\&T}

\opening{Dear Editor,}

I am pleased to submit the manuscript ``Illumination shift breaks the threshold: false-alarm operating points of anomaly detectors on MVTec AD 2'' for consideration as a research paper in the \emph{Journal of Electronic Imaging}.

Anomaly detectors are deployed with a decision threshold calibrated on defect-free images captured under one lighting condition. This paper measures what happens to that operating point when the illumination changes, on the public test split of MVTec AD 2 (eight scenarios, 47 scenario--condition pairs, 39 of them non-regular), with a frozen-feature patch-memory scorer on three backbones. At a threshold fixed to the 95th percentile of regular-lighting good scores, the false-positive rate on good images reaches 0.26--0.43 across the 39 conditions while recall stays at 0.57--0.61: illumination shift fails as false alarms, not as missed defects. A median-anchored threshold lowers FPR to 0.09--0.16 at a recall cost of 0.12--0.22, and the damage concentrates in across-capture lighting changes while over- and under-exposure are nearly free to repair. A label-free statistic of the batch (the shift of the score lower quartile) tracks the needed correction and can trigger the anchoring only on the batches that need it. A fully oracle recalibration adds at most 0.02 recall over MAT, so the remainder is a ranking loss, and threshold-free AU-PRO moves by only 0.04 across lighting types: reporting AU-PRO without the operating point hides the failure.

The paper is a benchmark analysis rather than a new detector or calibration algorithm; its deliverable is a per-condition measurement and two reporting rules for evaluations under illumination shift. We believe it fits the journal's interest in imaging measurement, machine vision, and evaluation methodology.

The manuscript is original, has not been published before, and is not under consideration elsewhere. Three other manuscripts by the same author on different topics are under review at the journal (anomaly-detector threshold calibration; box-annotation convention in detection mAP; a 1972 detection-probability model on modern detectors); the four studies share no data, methods or claims. The author has no competing interests to declare. This research received no external funding. The per-image scores, the distance maps and the scripts will be released in a public repository upon acceptance.

\closing{Yours sincerely,}

\end{letter}
\end{document}
"""
    (OUT / "cover_letter.tex").write_text(cover, encoding="utf-8")
    (OUT / "abstract_plain.txt").write_text(abstract.replace("**", "").strip() + "\n", encoding="utf-8")
    (OUT / "keywords_plain.txt").write_text(keywords.strip() + "\n", encoding="utf-8")
    print("tex written to", OUT, "| abstract words", len(abstract.split()))


if __name__ == "__main__":
    main()
