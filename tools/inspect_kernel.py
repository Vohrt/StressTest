"""Analyse the captured AIDA64 ray-trace kernel.

Disassembles docs/aida/CodeDump_RayTrace_X64_01070.bin (or a path passed on the
command line), reports the instruction mix, checks AVX-512 features, and
inspects register widths.  Uses `iced_x86` when installed and falls back to
`capstone` otherwise.
"""
import collections
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    REPO_ROOT / "docs" / "aida" / "CodeDump_RayTrace_X64_01070.bin"
)
code = PATH.read_bytes()
BASE = 0x140000000

op_count = collections.Counter()
feat = collections.Counter()
widths = collections.Counter()
rip = []

KEYS = (
    "vptestmd", "kortestw", "vgatherdps", "vgatherdpd",
    "vsqrtpd", "vsqrtps", "vdivpd", "vdivps", "vfmadd",
    "vcmppd", "vcmpps", "vcmp", "vpcmp", "vpbroadcastsd", "vpbroadcastss",
    "vpbroadcastd", "vmovupd", "vmovups", "kmov", "vaddpd",
    "vaddps", "vmulpd", "vmulps", "vsubpd", "vsubps", "vmaxpd",
    "vminpd", "vpermpd", "vblendmpd", "vmovddup", "vcvt",
    "vrndscale", "vexp2", "vgetmant", "rdtsc", "pause", "lock",
    "vbroadcastsd", "vbroadcastss",
)

try:
    import iced_x86  # type: ignore
    dec = iced_x86.Decoder(64, code, ip=BASE)
    fmt = iced_x86.Formatter(iced_x86.FormatterSyntax.INTEL)
    for ins in dec:
        text = fmt.format(ins)
        op = text.split(" ", 1)[0].lower()
        op_count[op] += 1
        for m in re.finditer(r"\b(zmm|ymm|xmm)\d+", text):
            widths[m.group(1)] += 1
        for key in KEYS:
            if key in text:
                feat[key] += 1
        if ins.is_ip_rel_memory_operand:
            rip.append((ins.ip, text, ins.ip_rel_memory_address))
except ImportError:
    from capstone import Cs, CS_ARCH_X86, CS_MODE_64  # type: ignore
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    for ins in md.disasm(code, BASE):
        text = f"{ins.mnemonic} {ins.op_str}".strip()
        op_count[ins.mnemonic.lower()] += 1
        for m in re.finditer(r"\b(zmm|ymm|xmm)\d+", text):
            widths[m.group(1)] += 1
        for key in KEYS:
            if key in text:
                feat[key] += 1
        for mr in re.finditer(r"\[rip\s*([+-])\s*0x([0-9a-fA-F]+)\]", text):
            disp = int(mr.group(2), 16) * (-1 if mr.group(1) == "-" else 1)
            rip.append((ins.address, text, ins.address + ins.size + disp))

print(f"file: {PATH}")
print(f"instructions: {sum(op_count.values())}, bytes: {len(code)}")

print("\n--- feature check ---")
for k in ("vptestmd", "kortestw", "vgatherdps", "vgatherdpd", "vcmppd", "vcmpps",
          "vcmp", "vpcmp", "vmovupd", "vmovups", "vsqrtpd", "vsqrtps",
          "vdivpd", "vdivps", "vfmadd", "kmov"):
    print(f"  {k:14s} {feat.get(k, 0)}")

print("\n--- register widths used ---")
for k, v in widths.most_common():
    print(f"  {k:4s} {v}")

print("\n--- top 20 opcodes ---")
for k, v in op_count.most_common(20):
    print(f"  {k:16s} {v}")

print(f"\n--- RIP-relative operands: {len(rip)} ---")
for ip, text, tgt in rip[:30]:
    print(f"  {ip:#012x}  {text:56s} -> {tgt:#x}")
