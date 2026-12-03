"""Word files without a Word library: new paragraphs, lists, tables and a picture in the styles of an existing .docx (Arial 13, lettered lists, numbered
headings). Used for the second edition of the maths guide and the one-page explanation. The source file is only read."""
from __future__ import annotations

import re
import zipfile
from xml.sax.saxutils import escape

TW = 9026  # text width in twentieths of a point (A4, one-inch margins)
RF = '<w:rFonts w:ascii="Arial" w:cs="Arial" w:eastAsia="Arial" w:hAnsi="Arial"/>'


class Writer:
    def __init__(self, source):
        self.z = {n: b for n, b in ((i.filename, zipfile.ZipFile(source).read(i.filename)) for i in zipfile.ZipFile(source).infolist())}
        self.doc = self.z["word/document.xml"].decode("utf8")
        self.num = self.z["word/numbering.xml"].decode("utf8")
        self.next_num = max(int(x) for x in re.findall(r'<w:num w:numId="(\d+)"', self.num)) + 1
        self.size = 26  # half-points
        self.pics = 0

    # ---------------------------------------------------------------- pieces (text may hold **bold**)
    def runs(self, t, bold=False, size=None, color=None):
        out = []
        for p in re.split(r"(\*\*[^*]+\*\*)", str(t)):
            if not p:
                continue
            b = bold or p.startswith("**")
            p = p[2:-2] if p.startswith("**") else p
            z = size or self.size
            out.append(f'<w:r><w:rPr>{RF}{"<w:b/><w:bCs/>" if b else ""}{f"""<w:color w:val="{color}"/>""" if color else ""}<w:sz w:val="{z}"/><w:szCs w:val="{z}"/></w:rPr><w:t xml:space="preserve">{escape(p)}</w:t></w:r>')
        return "".join(out)

    def p(self, t, align="both", after=140, bold=False, size=None, line=276, color=None, before=0):
        return f'<w:p><w:pPr><w:spacing w:before="{before}" w:after="{after}" w:line="{line}"/><w:jc w:val="{align}"/></w:pPr>{self.runs(t, bold, size, color)}</w:p>'

    def f(self, t):
        """A formula line."""
        return f'<w:p><w:pPr><w:spacing w:after="100" w:line="276"/><w:ind w:left="567"/><w:jc w:val="left"/></w:pPr>{self.runs(t, True)}</w:p>'

    def h(self, t, level=1):
        return (f'<w:p><w:pPr><w:pStyle w:val="Heading{level}"/><w:keepNext/><w:numPr><w:ilvl w:val="{level - 1}"/><w:numId w:val="2"/></w:numPr></w:pPr>'
                f'<w:r><w:rPr>{RF}<w:b/><w:bCs/><w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr><w:t xml:space="preserve">{escape(t)}</w:t></w:r></w:p>')

    def l(self, items, after=80, size=None, line=276):  # noqa: E743
        """A lettered list that starts again at (a)."""
        k = self.next_num
        self.next_num += 1
        self.num = self.num.replace("</w:numbering>", f'<w:num w:numId="{k}"><w:abstractNumId w:val="3"/><w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num></w:numbering>')
        return "".join(f'<w:p><w:pPr><w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="{k}"/></w:numPr><w:spacing w:after="{after}" w:line="{line}"/><w:jc w:val="both"/></w:pPr>{self.runs(t, size=size)}</w:p>' for t in items)

    def t(self, head, rows, widths, right=(), size=None, gap=120, pad=60):
        assert sum(widths) == TW, (sum(widths), head)
        bd = "".join(f'<w:{s} w:val="single" w:color="808080" w:sz="4"/>' for s in ("top", "left", "bottom", "right"))

        def cell(x, i, hdr):
            al = "center" if hdr else "right" if i in right else "left"
            return (f'<w:tc><w:tcPr><w:tcW w:type="dxa" w:w="{widths[i]}"/><w:tcBorders>{bd}</w:tcBorders>{"""<w:shd w:fill="D9D9D9" w:color="auto" w:val="clear"/>""" if hdr else ""}'
                    f'<w:tcMar><w:top w:type="dxa" w:w="{pad}"/><w:left w:type="dxa" w:w="80"/><w:bottom w:type="dxa" w:w="{pad}"/><w:right w:type="dxa" w:w="80"/></w:tcMar><w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr><w:jc w:val="{al}"/></w:pPr>{self.runs(x, hdr, size)}</w:p></w:tc>')
        body = "".join(f'<w:tr><w:trPr><w:cantSplit/>{"<w:tblHeader/>" if k == 0 else ""}</w:trPr>{"".join(cell(c, i, k == 0) for i, c in enumerate(r))}</w:tr>' for k, r in enumerate([head, *rows]))
        return (f'<w:tbl><w:tblPr><w:tblW w:type="dxa" w:w="{TW}"/><w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>{"".join(f"""<w:gridCol w:w="{w}"/>""" for w in widths)}</w:tblGrid>{body}</w:tbl>'
                f'<w:p><w:pPr><w:spacing w:after="{gap}"/></w:pPr></w:p>')

    def pic(self, png, width_pt, height_pt, alt):
        self.pics += 1
        k, rid = self.pics, f"rIdPic{self.pics}"
        self.z[f"word/media/added{k}.png"] = open(png, "rb").read()
        r = self.z["word/_rels/document.xml.rels"].decode("utf8")
        self.z["word/_rels/document.xml.rels"] = r.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/added{k}.png"/></Relationships>').encode("utf8")
        cx, cy = int(width_pt * 12700), int(height_pt * 12700)
        a, pi, wp = "http://schemas.openxmlformats.org/drawingml/2006/main", "http://schemas.openxmlformats.org/drawingml/2006/picture", "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
        rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        return (f'<w:p><w:pPr><w:spacing w:before="60" w:after="100"/><w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline xmlns:wp="{wp}" distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
                f'<wp:docPr id="{900 + k}" name="Picture {k}" descr="{escape(alt)}"/><a:graphic xmlns:a="{a}"><a:graphicData uri="{pi}"><pic:pic xmlns:pic="{pi}"><pic:nvPicPr><pic:cNvPr id="{900 + k}" name="added{k}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
                f'<pic:blipFill><a:blip xmlns:r="{rel}" r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
                f'</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')

    # ---------------------------------------------------------------- where they go
    def before_heading(self, title, xml):
        i = self.doc.index(f">{escape(title)}</w:t>")
        i = max(self.doc.rfind("<w:p>", 0, i), self.doc.rfind("<w:p ", 0, i))
        self.doc = self.doc[:i] + xml + self.doc[i:]

    def after_text(self, text, xml):
        i = self.doc.index(escape(text))
        i = self.doc.index("</w:p>", i) + 6
        self.doc = self.doc[:i] + xml + self.doc[i:]

    def add_rows(self, title, rows):
        """More rows for the first table after a heading, in the style of its last row."""
        i = self.doc.index(f">{escape(title)}</w:t>")
        j = self.doc.index("</w:tbl>", i)
        last = self.doc[self.doc.rfind("<w:tr>", 0, j):j]
        new = ""
        for r in rows:
            parts = iter(r)
            new += re.sub(r'(<w:t xml:space="preserve">)[^<]*(</w:t>)', lambda m: m.group(1) + escape(next(parts)) + m.group(2), last)
        self.doc = self.doc[:j] + new + self.doc[j:]

    def body(self, xml, margins=None):
        """Replace the whole text of the document (its page set-up and footer stay)."""
        s = self.doc[self.doc.rindex("<w:sectPr"):self.doc.index("</w:body>")]
        if margins:
            s = re.sub(r"<w:pgMar [^>]*/>", f'<w:pgMar w:top="{margins[0]}" w:right="{margins[1]}" w:bottom="{margins[2]}" w:left="{margins[3]}" w:header="400" w:footer="400" w:gutter="0"/>', s)
        self.doc = self.doc[:self.doc.index("<w:body>") + 8] + xml + s + "</w:body></w:document>"

    def title(self, t):
        c = self.z["docProps/core.xml"].decode("utf8")
        self.z["docProps/core.xml"] = (re.sub(r"<dc:title>[^<]*</dc:title>", f"<dc:title>{escape(t)}</dc:title>", c) if "<dc:title>" in c else c.replace("</cp:coreProperties>", f"<dc:title>{escape(t)}</dc:title></cp:coreProperties>")).encode("utf8")

    def save(self, path):
        self.z["word/document.xml"], self.z["word/numbering.xml"] = self.doc.encode("utf8"), self.num.encode("utf8")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as out:
            for n, b in self.z.items():
                out.writestr(n, b)


def text_of(path):
    s = zipfile.ZipFile(path).read("word/document.xml").decode("utf8")
    return [re.sub(r"<[^>]+>", "", "".join(re.findall(r"<w:t[ >][^<]*</w:t>|<w:t>[^<]*</w:t>", p))).replace("&amp;", "&").replace("&apos;", "'").replace("&lt;", "<").replace("&gt;", ">") for p in re.findall(r"<w:p[ >].*?</w:p>", s, flags=re.S)]
