"""HTML to readable text with the standard library."""

from html.parser import HTMLParser
import re

_SKIP = frozenset({'script', 'style', 'noscript', 'svg', 'template', 'iframe', 'head'})
_BLOCK = frozenset({'p', 'div', 'br', 'li', 'ul', 'ol', 'tr', 'table', 'section', 'article', 'header', 'footer',
                    'nav', 'main', 'aside', 'pre', 'blockquote', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'hr', 'dd', 'dt',
                    'figure', 'figcaption', 'form'})


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title: list[str] = []
        self._skip = 0
        self._in_title = False
        self._href: str | None = None

    def handle_starttag(self, tag, attrs):
        if tag == 'title':
            self._in_title = True
        if tag in _SKIP:
            self._skip += 1
            return
        if tag in _BLOCK:
            self.parts.append('\n')
        if self._skip:
            return
        if tag in {'h1', 'h2', 'h3', 'h4', 'h5', 'h6'}:
            self.parts.append('#' * int(tag[1]) + ' ')
        elif tag == 'li':
            self.parts.append('- ')
        elif tag == 'a':
            self._href = dict(attrs).get('href')

    def handle_endtag(self, tag):
        if tag == 'title':
            self._in_title = False
        if tag in _SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in _BLOCK:
            self.parts.append('\n')
        elif tag == 'a' and self._href and self._href.startswith('http') and not self._skip:
            self.parts.append(f' ({self._href})')
            self._href = None

    def handle_data(self, data):
        if self._in_title:
            self.title.append(data)
        elif not self._skip:
            self.parts.append(data)


def html_text(html: str) -> tuple[str, str]:
    """Return ``(title, text)`` for an HTML document."""
    parser = _Text()
    parser.feed(html)
    parser.close()
    text = ''.join(parser.parts)
    text = re.sub(r'[ \t\r\f\v]+', ' ', text)
    text = re.sub(r' *\n *', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    return ' '.join(''.join(parser.title).split()), text
