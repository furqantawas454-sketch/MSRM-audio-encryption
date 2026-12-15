# Writes numbers.tex: LaTeX macros for every number quoted in the text, from numbers.json.
import json, os
from common import HERE
d = json.load(open(os.path.join(HERE, "numbers.json")))
f = {"SepIter": "{:.0f}", "EqMinMod": "{:.2f}", "EqMaxMod": "{:.2f}", "EqR": "{:.2f}",
     "LEx": "{:.4f}", "LEy": "{:.4f}", "LEz": "{:.4f}", "LEw": "{:.4f}", "LEsum": "{:.4f}",
     "OnsetA": "{:.2f}", "OnsetB": "{:.2f}", "OnsetC": "{:.2f}", "OnsetK": "{:.2f}", "PlaneShareMin": "{:.2f}", "PlaneShareMax": "{:.2f}",
     "DomainN": "{:,.0f}", "DomainShare": "{:.1f}", "DomainMinLz": "{:.2f}", "InitSpreadW": "{:.3f}", "InitSpreadX": "{:.3f}",
     "KzeroX": "{:.4f}", "KzeroZ": "{:.4f}", "SampEnOurs": "{:.4f}", "KOurs": "{:.4f}",
     "BfNSCR": "{:.4f}", "BfNSCRmin": "{:.4f}", "BfBits": "{:.2f}", "BfTime": "{:.0f}", "ChTime": "{:.0f}", "BfErr": "{:,.0f}", "ChErr": "{:.0f}",
     "ChNSCRmin": "{:.4f}", "DiffRepBf": "{:.1f}", "DiffRepCh": "{:.0f}",
     "AvgEntSixteen": "{:.4f}", "AvgEntEight": "{:.4f}", "MaxCorr": "{:.4f}", "NSCRideal": "{:.4f}", "UACIideal": "{:.4f}",
     "AvgNSCR": "{:.4f}", "AvgUACI": "{:.4f}", "AvgNSCRframe": "{:.4f}", "KeyNSCRmin": "{:.4f}", "KeyNSCRmean": "{:.4f}",
     "EncSixty": "{:.2f}", "DecSixty": "{:.2f}", "RTF": "{:.4f}", "Thr": "{:.0f}", "EncTen": "{:.3f}", "RTFTen": "{:.4f}", "EncTenSixteen": "{:.3f}", "RTFSixteen": "{:.4f}", "DomainBad": "{:.0f}", "ChiFailRate": "{:.1f}", "ChiRuns": "{:.0f}", "ChiPmean": "{:.2f}"}
for k in list(d):
    if k.startswith("PhaseLE"):
        f[k] = "{:.3f}"
out = []
for k, v in d.items():
    s = f.get(k, "{}").format(v) if not isinstance(v, str) else v
    out.append(f"\\newcommand{{\\{k}}}{{{s.replace(',', '{,}')}}}")
open(os.path.join(HERE, "numbers.tex"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
