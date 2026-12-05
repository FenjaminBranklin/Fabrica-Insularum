"""R12: GUI language German / English.  Every visible text of the GUI goes through T(de, en); the language is a
setting (settings.json 'lang'), switching rebuilds the window.  Worker messages (pipeline logs) stay as written by
the pipeline; GUI-side status and error texts are translated."""
LANG = 'de'


def set_lang(lang):
    global LANG
    LANG = 'en' if str(lang).lower().startswith('en') else 'de'
    return LANG


def T(de, en):
    return en if LANG == 'en' else de


def num(v, digits=None):
    """Number with the thousands separator of the language (de 41.269 / en 41,269)."""
    s = f'{v:,.{digits}f}' if digits is not None else f'{v:,}'
    if LANG == 'de':
        s = s.replace(',', '\x00').replace('.', ',').replace('\x00', '.')
    return s


def yesno(v):
    return T('ja', 'yes') if v else T('nein', 'no')
