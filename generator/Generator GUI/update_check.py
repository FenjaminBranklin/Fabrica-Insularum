"""Check GitHub Releases without blocking or calling into Tk from the worker."""

import json
import math
import re
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


REPOSITORY = 'FenjaminBranklin/Fabrica-Insularum'
LATEST_RELEASE = f'https://api.github.com/repos/{REPOSITORY}/releases/latest'
ENABLED_KEY = 'check_for_updates'
LAST_CHECK_KEY = 'last_update_check'
CHECK_INTERVAL = 24 * 60 * 60

_NUMBER = r'(?:0|[1-9][0-9]*)'
_IDENTIFIERS = r'[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*'
_VERSION = re.compile(rf'v?({_NUMBER})\.({_NUMBER})\.({_NUMBER})'
                      rf'(?:-({_IDENTIFIERS}))?(?:\+{_IDENTIFIERS})?')


def _precedence(tag):
    match = _VERSION.fullmatch(tag)
    if match is None:
        raise ValueError('invalid release version')
    major, minor, patch, prerelease = match.groups()
    identifiers = []
    for item in prerelease.split('.') if prerelease else ():
        if item.isdigit():
            if len(item) > 1 and item.startswith('0'):
                raise ValueError('invalid numeric prerelease identifier')
            identifiers.append((0, int(item)))
        else:
            identifiers.append((1, item))
    return int(major), int(minor), int(patch), prerelease is None, identifiers


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_latest(current_version, log_error):
    """Return (version, release page) for a newer release, or None."""
    try:
        current = _precedence(current_version)
        request = Request(LATEST_RELEASE, headers={'User-Agent': f'Fabrica-Insularum/{current_version}'}, method='GET')
        with build_opener(_NoRedirect()).open(request, timeout=3) as response:
            release = json.load(response)
        tag = release['tag_name']
        if _precedence(tag) <= current:
            return None
        url = release['html_url']
        page = urlsplit(url)
        if (page.scheme != 'https' or page.netloc.lower() != 'github.com'
                or not page.path.lower().startswith(f'/{REPOSITORY.lower()}/releases/tag/')):
            raise ValueError('invalid release page')
        return tag.removeprefix('v'), url
    except HTTPError as error:
        log_error(f'HTTP {error.code}')
    except Exception as error:
        log_error(type(error).__name__)
    return None


def start_check(current_version, settings, save_settings, results):
    """Record an attempt before launching its daemon, then enqueue results for Tk."""
    if not settings.get(ENABLED_KEY, True):
        return None
    now = time.time()
    last = settings.get(LAST_CHECK_KEY)
    if isinstance(last, (int, float)) and 0 <= last < math.inf and now - last < CHECK_INTERVAL:
        return None

    settings[LAST_CHECK_KEY] = now
    if not save_settings(settings):
        results.put(('error', 'settings.json'))
        return None

    def run():
        release = fetch_latest(current_version, lambda message: results.put(('error', message)))
        if release is not None:
            results.put(('release', release))

    try:
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        return worker
    except RuntimeError as error:
        results.put(('error', type(error).__name__))
        return None
