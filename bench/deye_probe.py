#!/usr/bin/env python3
"""deye_probe.py — dump Modbus registers of the device behind a waveshare (raw RTU passthrough).

    python3 bench/deye_probe.py --host 192.168.1.202 --port 502 --unit 1 [--func 3] [--max 0x300]

Prints non-zero registers so you can pin the real register map of your Deye model.
Works against raw-RTU passthrough (ptc=0). For Modbus-TCP mode (ptc=1) add --mbap.
"""
import argparse
import socket
import struct


def crc16(data):
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def rtu(host, port, unit, func, start, count, to=2.0, mbap=False):
    pdu = bytes([unit, func]) + start.to_bytes(2, "big") + count.to_bytes(2, "big")
    if mbap:
        frame = b"\x00\x01\x00\x00" + len(pdu).to_bytes(2, "big") + pdu
    else:
        c = crc16(pdu)
        frame = pdu + bytes([c & 0xFF, c >> 8])
    s = socket.socket()
    s.settimeout(to)
    s.connect((host, port))
    s.sendall(frame)
    try:
        r = s.recv(1024)
    except Exception:
        r = b""
    s.close()
    if mbap:
        r = r[7:] if len(r) > 7 else b""
    if len(r) >= 5 and r[1] == func:
        bc = r[2]
        data = r[3:3 + bc]
        return [int.from_bytes(data[i:i + 2], "big") for i in range(0, bc, 2)]
    if len(r) >= 5 and r[1] == (func | 0x80):
        return f"EXC{r[2]}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.1.202")
    ap.add_argument("--port", type=int, default=502)
    ap.add_argument("--unit", type=int, default=1)
    ap.add_argument("--func", type=int, default=3, choices=[3, 4])
    ap.add_argument("--start", type=lambda x: int(x, 0), default=0)
    ap.add_argument("--max", type=lambda x: int(x, 0), default=0x300)
    ap.add_argument("--mbap", action="store_true")
    a = ap.parse_args()
    print(f"probing {a.host}:{a.port} unit {a.unit} func {a.func} 0x{a.start:04X}-0x{a.max:04X}")
    for start in range(a.start, a.max, 40):
        regs = rtu(a.host, a.port, a.unit, a.func, start, 40, mbap=a.mbap)
        if regs is None:
            continue
        if isinstance(regs, str):
            print(f"  0x{start:04X}: {regs}")
            continue
        nz = [(start + i, v) for i, v in enumerate(regs) if v != 0]
        if nz:
            line = "  ".join(f"0x{ad:04X}={v}" for ad, v in nz)
            # float decode for adjacent pairs
            fl = []
            for i in range(0, len(regs) - 1, 2):
                f = struct.unpack(">f", regs[i].to_bytes(2, "big") + regs[i + 1].to_bytes(2, "big"))[0]
                if abs(f) < 1e6:
                    fl.append(f"0x{start+i:04X}f={f:.2f}")
            print(f"  0x{start:04X}: {line}   | floats: {' '.join(fl)}")


if __name__ == "__main__":
    main()
