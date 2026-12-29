# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.

"""Regression tests for caption controls on individual HTML exports."""

from PIL import Image

from docling_core.types.doc import DocItemLabel, DoclingDocument, ImageRef, ImageRefMode, TableData


def test_table_html_add_caption() -> None:
    doc = DoclingDocument(name="table")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Table caption")
    data = TableData(num_rows=0, num_cols=1)
    data.add_row(["Cell content"])
    table = doc.add_table(data=data, caption=caption)

    assert "Table caption" in table.export_to_html(doc=doc)
    html = table.export_to_html(doc=doc, add_caption=False)
    assert "<caption" not in html
    assert "Table caption" not in html
    assert "Cell content" in html
    assert "Table caption" in table.export_to_html(doc=doc, add_caption=True)


def test_picture_html_add_caption() -> None:
    doc = DoclingDocument(name="picture")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Picture caption")
    image = ImageRef.from_pil(Image.new("RGB", (2, 2)), dpi=72)
    picture = doc.add_picture(image=image, caption=caption)

    assert "Picture caption" in picture.export_to_html(doc=doc)
    html = picture.export_to_html(doc=doc, add_caption=False, image_mode=ImageRefMode.EMBEDDED)
    assert "<figcaption" not in html
    assert "Picture caption" not in html
    assert "<img" in html
    assert "Picture caption" in picture.export_to_html(doc=doc, add_caption=True)
