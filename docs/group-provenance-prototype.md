# Optional group provenance prototype

Layout provenance belongs to `NodeItem`, so `DocItem`, `GroupItem` and
`ListGroup` share the existing `list[ProvenanceItem]` representation.
An omitted value defaults to an empty list. Empty group provenance is omitted
from JSON; content items retain their existing serialization of empty provenance.
Groups use `charspan=(0, 0)` because they have no own text buffer.

The group creation methods accept an optional keyword argument `prov`, following
the content creation methods. Multiple locations can be supplied through the
model's `prov` list. Document validation applies the existing page-boundary
clamping to group locations, including the body root.

An `InlineGroup` has no location of its own: `add_inline_group` has no `prov`
argument, and validation rejects a non-empty `prov` on a group with the `inline`
label. A located paragraph of runs is a located text item that holds the inline
group. DocLang writes both as one located `<text>` with mixed content, so only
one of them can read back exactly.

## Ownership and page membership

A bounding box belongs to the node on which it is stored. Children do not
inherit a group's bounding box.

A located group gives its pages to its parts that have no location of their
own. This is for layout blocks whose parts have no location of their own, for
example one bounding box for a block of several paragraphs. Below a located
group, an item without provenance is on the pages of its nearest located
ancestor: an item's own provenance always takes precedence. The body root does
not give its pages. Without located groups, page membership is unchanged.

The rule applies to page selection: `iterate_items(page_no=...)`,
`filter(page_nrs=...)`, and the serializers' `pages` parameter, for example
`export_to_markdown(page_no=...)`. Chunk metadata continues to refer to content
items and their own provenance.

Page filtering removes group provenance for discarded pages; concatenation and
reference normalization shift group page numbers alongside content page numbers.
Concatenation combines the source body roots' provenance on the resulting body
root.

## DocLang

DocLang allows an element head, and so a location, on `<group>` and `<list>`.

- A located `GroupItem` is emitted as a `<group>` whose head holds its label and
  location, also when `add_named_groups` is off. The `name` attribute is added
  only with `add_named_groups`, because the DocLang schema does not define it.
  A `<group>` with a location in its head is read back as a `GroupItem`, except
  directly inside a list item, where such a `<group>` keeps its existing meaning
  (the content of a list item without text).
- A located `ListGroup` carries its location in the `<list>` head. A list that
  is split into threaded blocks at page breaks carries, in each block, the
  location for that page; reading joins the locations again.
- A `<group>` holds one location. A generic group with locations on more than
  one page keeps its first location only.

## Schema

The JSON schema version is 1.14.0. The 1.14-to-1.13 downgrade projector removes
group provenance, including the body root, while preserving content provenance
and hierarchy. Old JSON documents load with empty group provenance.

Moving `prov` to `NodeItem` changes the key order of serialized content items:
`prov` now precedes `label`. The values do not change.

The deprecated `furniture` root is not part of this feature.
