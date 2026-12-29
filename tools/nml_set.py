#!/usr/bin/env python3
# From stag4dns (github.com/GeertBrethouwer/stag4dns, tools/), the same code.
"""Copy a stag4dns/HiCHAN input.nml and override (or add) namelist items.

    nml_set.py input.nml out.nml time:nstep=30 output:iout_restart=0 "init:restart_file='/abs/path'"
    nml_set.py input.nml --get init:restart_file          (prints the value, without quotes; empty if not set)

An override is inserted just before the closing '/' of its group, so that it comes after (and therefore replaces)
any earlier value of the same item; a group that is not in the file is appended. Quotes and '!' comments are
respected when the closing '/' is searched. Only the standard library is used.
"""
import re
import sys


def scan_groups(text):
    """[(name, start, end)]: name lower case, text[start] == '&', text[end] == '/'."""
    groups, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == '!':                                   # comment to end of line
            j = text.find('\n', i)
            i = n if j < 0 else j
            continue
        if c == '&':
            m = re.match(r'&(\w+)', text[i:])
            if not m:
                i += 1
                continue
            name, start, j, q = m.group(1).lower(), i, i + m.end(), None
            while j < n:
                d = text[j]
                if q:
                    if d == q:
                        q = None
                elif d in '\'"':
                    q = d
                elif d == '!':
                    k = text.find('\n', j)
                    j = n if k < 0 else k
                    continue
                elif d == '/':
                    break
                j += 1
            if j >= n:
                sys.exit(f'nml_set.py: group &{name} has no closing /')
            groups.append((name, start, j))
            i = j + 1
            continue
        i += 1
    return groups


def get_value(text, group, key):
    val = ''
    for name, s, e in scan_groups(text):
        if name != group:
            continue
        body = re.sub(r'!.*', '', text[s:e])           # good enough for reading a single item
        for m in re.finditer(r'(?i)\b' + re.escape(key) + r'\s*=\s*(\'[^\']*\'|"[^"]*"|[^,\s/]+)', body):
            val = m.group(1).strip('\'"')
    return val


def main():
    a = sys.argv[1:]
    if len(a) >= 3 and a[1] == '--get':
        g, k = a[2].split(':', 1)
        print(get_value(open(a[0]).read(), g.lower(), k))
        return
    if len(a) < 2:
        sys.exit(__doc__)
    text = open(a[0]).read()
    adds = {}
    for item in a[2:]:
        g, kv = item.split(':', 1)
        adds.setdefault(g.lower(), []).append(kv)
    done = set()
    for name, s, e in sorted(scan_groups(text), key=lambda t: -t[1]):   # from the end: positions stay valid
        if name in adds and name not in done:
            # on a line of its own: a separator (blank or end of line) is enough, and a comment or a
            # trailing comma on the previous line does not matter
            text = text[:e] + '\n  ' + ', '.join(adds[name]) + '\n' + text[e:]
            done.add(name)
    for g, kv in adds.items():
        if g not in done:
            text += f'\n&{g} ' + ', '.join(kv) + ' /\n'
    open(a[1], 'w').write(text)


if __name__ == '__main__':
    main()
