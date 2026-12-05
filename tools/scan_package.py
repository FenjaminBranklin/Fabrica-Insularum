"""Release check list: scan a release ZIP (or unpacked folder) for anything that must not be shipped.

The package may contain only own code, the Python runtime, documents and the generator's own reference tables.
No Ubisoft file and nothing derived from one (OG islands, OG modules, OG slot data, extracted templates, decoded
payloads, generated mods, work/ runtime data).  The app reads all of that from the user's installation at first
start (prepare_data.py).

    python tools/scan_package.py <zip or folder> [--json report.json] [--manifest generator/refdata/game_files.json]

Rules (FAIL = exit code 1):
  ext       file extension of a game file (.a7m .a7minfo .a7t .rda .dds .tmc .ifo ...)
  hash      SHA-256 equal to one of the original files listed in refdata/game_files.json
  magic     content starts like an RDA archive / FileDB document of the game (any extension)
  path      path of runtime or game-derived data: generator/work/, og-decoded, og-islands, og-minfo, game-extract,
            decoded/, tpl/, m1/lib, xl04*, render-tex, render-props, Generator Seeds/Karten, installed mods
  mod       a generated mod (modinfo.json + data/) inside the package
  docs      README.md / README.en.md / LICENSE / THIRD_PARTY_NOTICES.md (with TAMPER) / RECHTSHINWEIS.md missing
Reported, not failing (WARN):
  table     shipped own measurement tables (refdata/work: numbers measured on the OG islands, no game file);
            listed explicitly with size so a reviewer sees exactly what they are
  devpath   personal paths in shipped content, including UTF-16LE strings
  big       data file > 2 MB outside the Python runtime (_internal/)
"""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path, PurePosixPath

GAME_EXT = {'.a7m', '.a7t', '.a7te', '.a7minfo', '.a7tinfo', '.a7me', '.rda', '.dds', '.tmc', '.ctt', '.cfg', '.ifo',
            '.fc', '.rdm', '.rdp', '.cdf', '.bnk', '.wem', '.anm', '.prp', '.cfgx', '.rdx'}
FORBIDDEN_PARTS = [  # (regex on the lower-case posix path, reason)
    (r'(^|/)generator/work/', 'runtime folder generator/work (filled at first start)'),
    (r'(^|/)(og-decoded|og-islands|og-minfo|game-extract|render-tex|render-props)(/|$)', 'extracted / decoded game data'),
    (r'(^|/)xl04[^/]*', 'export template payload of an OG island'),
    (r'(^|/)(decoded|tpl|tplxml|og-raw)/', 'decoded OG islands / templates'),
    (r'(^|/)m1/lib/|(^|/)g2/lib/', 'OG module library'),
    (r'og-slots|og-mines|og-b1|og-b3|og-k1|og-dlc|og-vulkan|og-sizes', 'OG slot / object / size data'),
    (r'(^|/)generator seeds/|(^|/)generator karten/', 'generated islands / maps'),
    (r'(^|/)mods/[^/]+/data/', 'installed mod content'),
]
# R2: TAMPER's map-mod skeleton (MIT, Taludas) as one zip.  Its .a7te are TAMPER's own files: none is byte-identical
# to any of the 90 Latium/Albion template .a7t/.a7te of the game (SHA-256, source/release-r2/README.md); the
# pre-baked .a7t (identical game files) are left out and read by the first start from the user's game.
SKELETON_ZIP = 'generator/vendor/tamper-skeleton.zip'
SKELETON_WHY = 'TAMPER skeleton .a7te (own TAMPER file, not byte-identical to a game template; .a7t not shipped)'
ALLOWED_TABLES = {  # own measurement tables (statistics of the OG islands, no game file) - shipped since R9
    'generator/refdata/work/gen2/og-stats.json': 'shape statistics per OG island (makro_v2 og)',
    'generator/refdata/work/gen3/og-gates.json': 'gate reference values (OG XL01-04 + own Sinus Viridis 1.12)',
    'generator/refdata/work/v16-table.npy': 'own 51x41 height lookup table',
    'generator/refdata/work/og-cache/tint-classes.npy': 'own 4x3 tint class table',
    'generator/refdata/work/r4/rockmap.json': 'own roman -> DLC01 rock prop pairing (asset path names + own bounding-box match, no game file content)',
    'generator/refdata/game_files.json': 'list of the original files to read: path, size, SHA-256 only',
}
REQUIRED_DOCS = ['Fabrica-Insularum.exe', 'README.md', 'RELEASE-NOTES.md', 'BUILD.md',
                 'LICENSE', 'THIRD_PARTY_NOTICES.md', 'RECHTSHINWEIS.md']
TEXT_EXT = {'.py', '.md', '.txt', '.json', '.cmd', '.ps1', '.xml', '.cfg', '.ini', '.yaml', '.yml'}
DEV_RX = re.compile(rb"[A-Z]:[/\\]+Users[/\\]+(?![<%{])[^/\\\s'\":]+[/\\]+|"
                    rb"Documents[/\\]+Codex[/\\]+20\d\d|/home/(?![<%{])[^/\s'\":]+/", re.I)
PRIVATE_IP = re.compile(rb"(?<![.\d])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\."
                        rb"\d{1,3}\.\d{1,3}(?![.\d])")
SECRET = re.compile(rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|"
                    rb"(?:sshpass\s+-p\s+|(?:password|passwd|ssh_password|api_key|access_token)\s*['\"]?\s*[:=]\s*)"
                    rb"['\"][^'\"\r\n]+['\"]", re.I)
RDA_MAGIC = [b'Resource File V2.2', 'Resource File V2.0'.encode('utf-16-le')]


def members(src):
    """(posix path inside the package root, size, read()) for a ZIP or a folder."""
    src = Path(src)
    if src.is_file():
        zf = zipfile.ZipFile(str(src))
        names = [i for i in zf.infolist() if not i.is_dir()]
        roots = {PurePosixPath(i.filename).parts[0] for i in names}
        strip = len(roots) == 1 and all(len(PurePosixPath(i.filename).parts) > 1 for i in names)
        for i in names:
            rel = '/'.join(PurePosixPath(i.filename).parts[1:]) if strip else i.filename
            yield rel, i.file_size, (lambda i=i: zf.read(i))
    else:
        for p in sorted(src.rglob('*')):
            if p.is_file():
                yield p.relative_to(src).as_posix(), p.stat().st_size, (lambda p=p: p.read_bytes())


def private_content(relative, data, report, scan_configuration):
    # Check ASCII and UTF-16LE byte strings, including paths in runtime binaries.
    variants = [data]
    if b'\x00' in data:
        variants.append(data.replace(b'\x00', b''))
    ci_path = rb"(?i)c:[/\\]+users[/\\]+runneradmin[/\\]+appdata[/\\]+local[/\\]+temp[/\\]+"
    wheel_ci = relative.startswith('_internal/scipy/') or re.fullmatch(
        r'_internal/(?:numpy|scipy)-[\d.]+\.dist-info/DELVEWHEEL', relative)
    for content in variants:
        if wheel_ci:
            # Public wheel CI service account and a literal upstream example.
            content = re.sub(ci_path, b'', content).replace(b'/home/.../', b'')
        if DEV_RX.search(content):
            report['fail'].append(dict(rule='devpath', path=relative))
            break
    if scan_configuration and PRIVATE_IP.search(data):
        report['fail'].append(dict(rule='private-address', path=relative))
    if scan_configuration and SECRET.search(data):
        report['fail'].append(dict(rule='credential', path=relative))


def scan(src, manifest=None):
    rep = dict(source=Path(src).name, files=0, bytes=0, fail=[], warn=[], tables=[])
    game_hashes = set()
    files = list(members(src))
    names = {r for r, _, _ in files}
    man = manifest
    if man is None:
        for r, _, rd in files:
            if r == 'generator/refdata/game_files.json':
                man = json.loads(rd().decode('utf-8'))
    if man:
        for f in man.get('files', []) + man.get('payloads', []):
            game_hashes.add(f['sha256'])
    rep['manifest_hashes'] = len(game_hashes)
    if not game_hashes:
        rep['fail'].append(dict(rule='manifest', path='generator/refdata/game_files.json', why='missing hash list'))
    for rel, size, rd in files:
        rep['files'] += 1
        rep['bytes'] += size
        low = rel.lower()
        suf = PurePosixPath(low).suffix
        runtime = low.startswith('_internal/')
        if suf in GAME_EXT:
            rep['fail'].append(dict(rule='ext', path=rel))
        for rx, why in FORBIDDEN_PARTS:
            if re.search(rx, low) and rel not in ALLOWED_TABLES:
                rep['fail'].append(dict(rule='path', path=rel, why=why))
                break
        if low.endswith('modinfo.json') and not runtime:
            rep['fail'].append(dict(rule='mod', path=rel))
        data = rd()
        private_content(rel, data, rep, not runtime and suf in TEXT_EXT)
        if data is not None:
            if hashlib.sha256(data).hexdigest() in game_hashes:
                rep['fail'].append(dict(rule='hash', path=rel))
            head = data[:64]
            if any(head.startswith(m) for m in RDA_MAGIC):
                rep['fail'].append(dict(rule='magic', path=rel, why='RDA archive'))
            if size > 2_000_000 and suf not in ('.exe', '.dll', '.pyd') and not runtime:
                rep['warn'].append(dict(rule='big', path=rel, bytes=size))
        if suf == '.zip':            # R2: nested archives are scanned too (TAMPER skeleton)
            import io
            with zipfile.ZipFile(io.BytesIO(data if data is not None else rd())) as inner:
                for ii in inner.infolist():
                    if ii.is_dir():
                        continue
                    irel = rel + '!' + ii.filename
                    isuf = PurePosixPath(ii.filename.lower()).suffix
                    idata = inner.read(ii)
                    private_content(irel, idata, rep, isuf in TEXT_EXT)
                    if hashlib.sha256(idata).hexdigest() in game_hashes:
                        rep['fail'].append(dict(rule='hash', path=irel))
                    if any(idata[:64].startswith(m) for m in RDA_MAGIC):
                        rep['fail'].append(dict(rule='magic', path=irel, why='RDA archive'))
                    if isuf in GAME_EXT:
                        if rel == SKELETON_ZIP and isuf == '.a7te':
                            rep['tables'].append(dict(path=irel, bytes=ii.file_size, what=SKELETON_WHY))
                        else:
                            rep['fail'].append(dict(rule='ext', path=irel))
                    if ii.filename.lower().endswith('modinfo.json') and rel != SKELETON_ZIP:
                        rep['fail'].append(dict(rule='mod', path=irel))
        if rel in ALLOWED_TABLES:
            rep['tables'].append(dict(path=rel, bytes=size, what=ALLOWED_TABLES[rel]))
        elif low.startswith('generator/refdata/') and not low.endswith(('.md', '.txt')):
            rep['fail'].append(dict(rule='path', path=rel, why='refdata file not on the reviewed list'))
    for d in REQUIRED_DOCS:
        if d not in names:
            rep['fail'].append(dict(rule='docs', path=d, why='missing'))
    tp = [rd for r, _, rd in files if r == 'THIRD_PARTY_NOTICES.md']
    if tp and b'TAMPER' not in tp[0]():
        rep['fail'].append(dict(rule='docs', path='THIRD_PARTY_NOTICES.md', why='no TAMPER licence note'))
    rep['mb'] = round(rep['bytes'] / 1e6, 1)
    rep['ok'] = not rep['fail']
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('src')
    ap.add_argument('--json')
    ap.add_argument('--manifest')
    a = ap.parse_args(argv)
    man = json.loads(Path(a.manifest).read_text(encoding='utf-8')) if a.manifest else None
    rep = scan(a.src, man)
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding='utf-8')
    print('Paket / package: %s - %d Dateien, %.1f MB, %d Spieldatei-Pruefsummen' % (rep['source'], rep['files'], rep['mb'],
                                                                                   rep['manifest_hashes']))
    for f in rep['fail'][:40]:
        print('FAIL %-6s %s %s' % (f['rule'], f['path'], f.get('why', '')))
    for w in rep['warn'][:40]:
        print('WARN %-6s %s' % (w['rule'], w['path']))
    for t in rep['tables']:
        print('TABLE  %s (%d B): %s' % (t['path'], t['bytes'], t['what']))
    print('ERGEBNIS / RESULT:', 'OK - keine Spieldaten' if rep['ok'] else '%d Verstoesse' % len(rep['fail']))
    return 0 if rep['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
