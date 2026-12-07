"""Which Bulwark newsletter an article belongs to, from its link.
Substack's public post API gives the post's section id; the site's pages embed the list of sections (id, slug, name).
Returns one of collage.NEWSLETTERS' keys, or None for articles outside the newsletters (podcasts, the main site, ...),
which get the default brand-red card.
Usage: python3 newsletter.py <article url>"""
import json, re, sys, urllib.request
from urllib.parse import urlparse

# Substack section slug -> our newsletter key (sections not listed here use the default red card)
SECTION_TO_KEY = {
    'thetriad': 'triad', 'morningshots': 'morning-shots', 'presspass': 'press-pass', 'false-flag': 'false-flag',
    'the-opposition': 'the-opposition', 'receipts': 'receipts', 'screentime': 'hollywood',
    'huddled-masses': 'huddled-masses', 'the-breakdown': 'the-breakdown', 'overtime': 'overtime',
    'thefocusgroup': 'focus-group',
}
UA = {'User-Agent': 'Mozilla/5.0 (quote-card build)'}

def _get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
        return r.read().decode('utf-8', 'ignore')

def sections(page_html):
    """section id -> slug, from the section objects embedded in any page of the site"""
    s = page_html.replace('\\"', '"'); out = {}
    for m in re.finditer(r'\{"id":(\d+),[^{}]*?"slug":"([^"]+)","name":"[^"]+"', s): out[int(m.group(1))] = m.group(2)
    for m in re.finditer(r'"id":(\d+),"created_at":"[^"]*","updated_at":"[^"]*","publication_id":\d+,"name":"[^"]+"[^{}]*?"slug":"([^"]+)"', s):
        out[int(m.group(1))] = m.group(2)
    return out

def newsletter_for(url):
    u = urlparse(url); slug = u.path.rstrip('/').split('/p/')[-1]
    base = f'{u.scheme}://{u.netloc}'
    post = json.loads(_get(f'{base}/api/v1/posts/{slug}'))
    sid = post.get('section_id')
    if not sid: return None
    sec = (post.get('section') or {}).get('slug') or sections(_get(url)).get(int(sid))
    return SECTION_TO_KEY.get(sec)

if __name__ == '__main__':
    print(newsletter_for(sys.argv[1]))
