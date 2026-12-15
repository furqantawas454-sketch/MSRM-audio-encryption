# Encryption and decryption time for several sample rates, channel counts and durations, both modes.
import numpy as np, time, platform, os
from common import *
from cipher import MSRMCipher, L as WL

cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")]
cpu_name = cpu[0] if cpu else platform.processor(); ncore = os.cpu_count()
setnum(CPU=cpu_name, Cores=str(ncore))
xl, srl = load("LONG")
configs = [("8 kHz mono", 8000, 1), ("16 kHz mono", 16000, 1), ("44.1 kHz stereo", 44100, 2)]
durs = [1, 3, 10, 30, 60]
MSRMCipher(KEY, NONCE).decrypt(MSRMCipher(KEY, NONCE).encrypt(xl[:5000]))      # JIT warm-up
MSRMCipher(KEY, NONCE, mode="file").decrypt(MSRMCipher(KEY, NONCE, mode="file").encrypt(xl[:5000]))
res = {}
for name, sr, ch in configs:
    for mode in ["stream", "file"]:
        for d in durs:
            n = sr * d
            x = xl[:n, :ch] if n <= xl.shape[0] else np.resize(xl[:, :ch], (n, ch))
            te, td = [], []
            for rep in range(3):
                t0 = time.perf_counter(); c = MSRMCipher(KEY, NONCE, mode=mode); ct = c.encrypt(x); te.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); y = c.decrypt(ct); td.append(time.perf_counter() - t0)
            assert np.array_equal(x, y)
            res[(name, mode, d)] = (min(te), min(td), x.size)
            print(name, mode, d, round(min(te), 3), round(min(td), 3))
rows = []
for name, sr, ch in configs:
    for mode in ["stream", "file"]:
        te, td, ns = res[(name, mode, 60)]
        te10, td10, _ = res[(name, mode, 10)]
        rows.append([name, mode, f"{te10:.3f}", f"{td10:.3f}", f"{te:.3f}", f"{td:.3f}", f"{te / 60:.4f}", f"{ns / te / 1e6:.2f}"])
e = res[("44.1 kHz stereo", "stream", 60)]; setnum(EncSixty=e[0], DecSixty=e[1], RTF=e[0] / 60, Thr=e[2] / e[0] / 1e6)
e = res[("44.1 kHz stereo", "stream", 10)]; setnum(EncTen=e[0], RTFTen=e[0] / 10)
e = res[("16 kHz mono", "stream", 10)]; setnum(EncTenSixteen=e[0], RTFSixteen=e[0] / 10)
write_table("t_speed", "Encryption and decryption time and real-time factor (RTF) for several audio formats.",
            "tab:speed", ["Format", "Mode", "Enc. 10 s (s)", "Dec. 10 s (s)", "Enc. 60 s (s)", "Dec. 60 s (s)", "RTF", "Msamples/s"], rows, align="llrrrrrr", size="scriptsize")

fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3))
cols = [C1, C2, C3]
for k, (name, sr, ch) in enumerate(configs):
    for mode, ls, mk in [("stream", "-", "o"), ("file", "--", "s")]:
        axs[0].loglog(durs, [res[(name, mode, d)][0] for d in durs], ls=ls, marker=mk, ms=3, color=cols[k], lw=1, label=f"{name}, {mode}")
        axs[1].semilogx(durs, [res[(name, mode, d)][0] / d for d in durs], ls=ls, marker=mk, ms=3, color=cols[k], lw=1)
axs[0].set_xlabel("audio duration (s)"); axs[0].set_ylabel("encryption time (s)"); axs[0].legend(frameon=False, fontsize=6.5)
axs[0].set_title("(a) encryption time", fontsize=8.5)
axs[1].set_xlabel("audio duration (s)"); axs[1].set_ylabel("real-time factor"); axs[1].set_title("(b) real-time factor (1 = live limit)", fontsize=8.5)
fig.tight_layout(w_pad=1.5)
savefig(fig, "fig_speed")
