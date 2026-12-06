#!/usr/bin/env python3
"""Compile original and runtime wire layouts for ARM, then compare all fields.

No reference or course files are modified. The compiler is the ABI authority;
this does not use host sizeof(), packed structs, or manually duplicated offsets.
"""
from pathlib import Path
import os
import re
import shutil
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'docs/vc04_ref'
CC = os.environ.get('ARM_CC', shutil.which('arm-none-eabi-gcc') or '/opt/homebrew/bin/arm-none-eabi-gcc')
OCP = str(Path(CC).with_name('arm-none-eabi-objcopy'))


def clean(s):
    return re.sub(r'/\*.*?\*/|//[^\n]*', '', s, flags=re.S)


def definition(s, name):
    match = re.search(r'(struct|union) ' + name + r'\s*\{', s)
    if not match:
        raise ValueError(name)
    depth, end = 1, match.end()
    while depth:
        depth += (s[end] == '{') - (s[end] == '}')
        end += 1
    return s[match.start():end + 1]


bootstrap = '''#include <stdint.h>
#include <stddef.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef int32_t s32;
typedef int64_t s64;
struct s32_fract { int32_t numerator, denominator; };
#define BIT(n) (1u << (n))
#define MMAL_FORMAT_EXTRADATA_MAX_SIZE 128
'''
mmal_files = ['mmal-msg-common.h', 'mmal-msg-format.h', 'mmal-msg-port.h', 'mmal-msg.h', 'mmal-encodings.h']
original = '\n'.join(re.sub(r'^#include.*$', '', (REF / n).read_text(), flags=re.M) for n in mmal_files)
core_h = (REF / 'vchiq_core.h').read_text()
core_c = (REF / 'vchiq_core.c').read_text()
vchiq_names = ['remote_event', 'vchiq_header', 'vchiq_slot_info', 'vchiq_shared_state',
               'vchiq_slot_zero', 'vchiq_open_payload', 'vchiq_openack_payload', 'pagelist']
vchiq_sources = [core_h, (REF / 'vchiq.h').read_text(), core_h, core_h,
                 core_h, core_c, core_c, (REF / 'vchiq_pagelist.h').read_text()]
original += '\n' + (REF / 'vchiq_cfg.h').read_text()
original += '\n' + re.search(r'enum vchiq_connstate \{.*?\n\};', core_h, re.S)[0]
original += '\n' + re.search(r'enum \{\s*VCHIQ_SRVSTATE_FREE,.*?\n\};', core_h, re.S)[0]
original += '\n' + '\n'.join(re.findall(r'^#define VCHIQ_MSG_\w+\s+\d+[^\n]*', core_c, re.M))
original += '\n#define VCHIQ_SLOT_SIZE 4096\n'
original += '\n' + re.search(r'#define VCHIQ_MAKE_FOURCC.*?\n[^\n]*', (REF / 'vchiq.h').read_text())[0]

debug = re.search(r'enum \{\s*DEBUG_ENTRIES,.*?\n\};', core_h, re.S)[0]
original += '\n#define VCHIQ_ENABLE_DEBUG 1\n' + debug
for name, source in zip(vchiq_names, vchiq_sources):
    original += '\n' + definition(source, name)

# Every direct field of every MMAL wire struct/union (including nested video
# fields). mmal_es_format_local intentionally contains CPU pointers, not wire.
wire_names = re.findall(r'(?:struct|union) (mmal_\w+)\s*\{', original)
wire_names = [n for n in wire_names if n != 'mmal_es_format_local'] + vchiq_names
checks = []
for name in wire_names:
    d = clean(definition(original, name))
    kind = d.split()[0]
    checks.append((name + '.sizeof', f'sizeof({kind} {name})'))
    checks.append((name + '.alignof', f'_Alignof({kind} {name})'))
    if name == 'mmal_buffer_header_type_specific':
        fields = ['u', 'u.video', 'u.video.planes', 'u.video.offset', 'u.video.pitch', 'u.video.flags']
    else:
        body = d[d.index('{') + 1:d.rindex('}')]
        fields = []
        for decl in body.split(';'):
            decl = decl.strip()
            if not decl:
                continue
            # Each reference declaration names one member (including arrays).
            field = re.search(r'(\w+)\s*(?:\[[^]]*\])?\s*$', decl)
            if not field:
                raise ValueError((name, decl))
            member = field[1]
            if name == 'mmal_msg' and member not in ('h', 'u'):
                member = 'u.' + member
            fields.append(member)
    for field in fields:
        # Linux calls this member __unused; libpi defines that as a macro.
        runtime_field = 'reserved' if name == 'remote_event' and field == '__unused' else field
        checks.append((name + '.' + field, f'offsetof({kind} {name}, FIELD_{len(checks)})', field, runtime_field))

# Also compare all message IDs, status/port/action enums, flags and encodings.
constants = set(re.findall(r'^#define\s+(MMAL_\w+|VC_MMAL_\w+)\s+(?!\()', clean(original), re.M))
for enum in re.findall(r'enum\s+\w+\s*\{(.*?)\}', clean(original), re.S):
    constants.update(re.findall(r'\b(MMAL_\w+)\b\s*(?:=|,|$)', enum))
constants.discard('MMAL_ENCODINGS_H')
constants.discard('MMAL_MSG_H')
constants.discard('MMAL_MSG_COMMON_H')
constants.discard('MMAL_MSG_FORMAT_H')
constants.update(re.findall(r'\b(VCHIQ_(?:CONNSTATE|SRVSTATE)_\w+)\b', original))
constants.update(re.findall(r'^#define (VCHIQ_MSG_\w+)\s+\d+', original, re.M))
constants.update(['VCHIQ_VERSION', 'VCHIQ_VERSION_MIN', 'VCHIQ_SLOT_SIZE', 'VCHIQ_MAX_SLOTS', 'VCHIQ_MAX_SLOTS_PER_SIDE'])
for expr in ["VCHIQ_MAKE_FOURCC('V','C','H','I')", "VCHIQ_MAKE_FOURCC('m','m','a','l')"]:
    checks.append((expr, expr))
for name in sorted(constants):
    checks.append((name, name))

with tempfile.TemporaryDirectory(dir=ROOT / 'tests', prefix='abi-') as tmp:
    tmp = Path(tmp)
    outputs = []
    for label, headers in [('reference', bootstrap + original),
                           ('runtime', '#include "mmal-wire.h"\n#include "vchiq.h"\n')]:
        defs, expressions = [], []
        for i, item in enumerate(checks):
            if len(item) == 4:
                defs.append(f'#define FIELD_{i} {item[2 if label == "reference" else 3]}')
            expressions.append(f'(uint32_t)({item[1]})')
        source = headers + '\n' + '\n'.join(defs) + '\n'
        source += '__attribute__((section(".abi"),used)) const uint32_t abi[] = {\n'
        source += ',\n'.join(expressions) + '\n};\n'
        (tmp / (label + '.c')).write_text(source)
        subprocess.run([CC, '-std=gnu11', '-mcpu=arm1176jzf-s', '-ffreestanding',
                        '-Wall', '-Werror', '-I' + str(ROOT / 'pi/runtime'), '-c',
                        str(tmp / (label + '.c')), '-o', str(tmp / (label + '.o'))], check=True)
        subprocess.run([OCP, '-O', 'binary', '-j', '.abi', str(tmp / (label + '.o')),
                        str(tmp / (label + '.bin'))], check=True)
        outputs.append((tmp / (label + '.bin')).read_bytes())
    a, b = [struct.unpack('<' + 'I' * (len(v)//4), v) for v in outputs]
    differences = [(checks[i][0], x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert len(a) == len(b) == len(checks)
    assert not differences, differences
    print(f'PASS: {len(wire_names)} wire types, {len(checks)} ARM ABI/constant comparisons against docs/vc04_ref')
