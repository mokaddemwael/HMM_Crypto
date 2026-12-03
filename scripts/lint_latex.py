"""Vérification statique légère des documents LaTeX (sans compilateur).

Détecte les erreurs de compilation les plus courantes : fichiers \\input / figures manquants,
macros générées non définies, \\ref sans \\label, \\cite sans \\bibitem, environnements ou accolades
déséquilibrés. Ne remplace PAS une vraie compilation (pdflatex), mais évite les fautes évidentes.

Utilisation :  python scripts/lint_latex.py report/rapport.tex report/soutenance.tex
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines())


def lint(path: Path) -> list[str]:
    errs: list[str] = []
    base = path.parent
    raw = path.read_text(encoding="utf-8")
    tex = strip_comments(raw)

    # fichiers référencés
    for m in re.finditer(r"\\input\{([^}]+)\}", tex):
        if not (base / m.group(1)).exists():
            errs.append(f"\\input introuvable : {m.group(1)}")
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        if not (base / m.group(1)).exists():
            errs.append(f"figure introuvable : {m.group(1)}")

    # macros générées : toutes celles utilisées doivent être définies dans macros.tex
    macros_file = base / "tables" / "macros.tex"
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", macros_file.read_text(encoding="utf-8"))) \
        if macros_file.exists() else set()
    local = set(re.findall(r"\\(?:re)?newcommand\{\\(\w+)\}", tex))
    for name in sorted(set(re.findall(r"\\((?:btc|eth|sim)\w+)", tex))):
        if name not in defined | local:
            errs.append(f"macro non définie : \\{name}")

    # références croisées
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    for t in sorted(base.glob("tables/*.tex")):  # labels dans les tableaux générés
        labels |= set(re.findall(r"\\label\{([^}]+)\}", t.read_text(encoding="utf-8")))
    for m in re.finditer(r"\\ref\{([^}]+)\}", tex):
        if m.group(1) not in labels:
            errs.append(f"\\ref sans \\label : {m.group(1)}")
    bibs = set(re.findall(r"\\bibitem\{([^}]+)\}", tex))
    for m in re.finditer(r"\\cite\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            if k.strip() not in bibs:
                errs.append(f"\\cite sans \\bibitem : {k.strip()}")

    # environnements équilibrés
    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        if m.group(1) == "begin":
            stack.append(m.group(2))
        elif not stack or stack.pop() != m.group(2):
            errs.append(f"\\end{{{m.group(2)}}} inattendu")
    if stack:
        errs.append(f"environnements non fermés : {stack}")

    # accolades équilibrées (hors \{ \})
    flat = re.sub(r"\\[{}]", "", tex)
    if flat.count("{") != flat.count("}"):
        errs.append(f"accolades déséquilibrées : {flat.count('{')} ouvrantes / {flat.count('}')} fermantes")
    return errs


def main() -> int:
    files = [Path(a) for a in sys.argv[1:]] or [Path("report/rapport.tex"), Path("report/soutenance.tex")]
    # inclut aussi les tableaux générés
    files += sorted(Path("report/tables").glob("*.tex")) if Path("report/tables").exists() else []
    bad = 0
    for f in files:
        if f.name == "macros.tex" or f.parent.name == "tables":
            raw = strip_comments(f.read_text(encoding="utf-8"))
            e = []
            stack = []
            for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", raw):
                if m.group(1) == "begin":
                    stack.append(m.group(2))
                elif not stack or stack.pop() != m.group(2):
                    e.append("environnement déséquilibré")
            flat = re.sub(r"\\[{}]", "", raw)
            if stack or flat.count("{") != flat.count("}"):
                e.append("accolades/environnements déséquilibrés")
        else:
            e = lint(f)
        print(f"{'OK  ' if not e else 'ERR '} {f}")
        for x in e:
            print(f"      - {x}")
        bad += bool(e)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
