from docling_core.transforms.deserializer import DocLangSourceMap
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer


def test_deserialize_collects_source_bindings_without_changing_document() -> None:
    xml = """<doclang>
  <heading level="2">Section</heading>
  <text><thread thread_id="7"/>first</text>
  <text><thread thread_id="7"/>second</text>
  <list><ldiv/><content>item</content></list>
  <table><ched/>Head<fcel/>Value<nl/></table>
</doclang>"""
    source_map = DocLangSourceMap()
    doc = DocLangDocDeserializer().deserialize_str(xml, source_map=source_map)

    assert doc == DocLangDocDeserializer().deserialize_str(xml)
    first_thread = source_map.targets_by_xpath["/d:doclang/d:text[1]"]
    assert first_thread == source_map.targets_by_xpath["/d:doclang/d:text[2]"]
    assert source_map.targets_by_xpath["/d:doclang/d:list[1]/d:ldiv[1]"].kind == "item"
    assert source_map.targets_by_xpath["/d:doclang/d:table[1]/d:ched[1]"].row == 0
    assert source_map.targets_by_xpath["/d:doclang/d:table[1]/d:fcel[1]"].col == 1

    bindings = dict(source_map.targets_by_xpath)
    doc._hierarchize()
    assert source_map.targets_by_xpath == bindings


def test_source_xpaths_count_the_siblings_of_the_same_name() -> None:
    xml = """<doclang>
  <text>a</text>
  <heading level="2">b</heading>
  <text>c</text>
  <table><fcel/>1<fcel/>2<nl/><fcel/>3<fcel/>4<nl/></table>
  <text>d</text>
  <table><fcel/>5<nl/></table>
</doclang>"""
    source_map = DocLangSourceMap()
    doc = DocLangDocDeserializer().deserialize_str(xml, source_map=source_map)

    texts = {item.text: item.self_ref for item in doc.texts}
    items = {xpath: target.item_ref for xpath, target in source_map.targets_by_xpath.items() if target.kind == "item"}
    assert items == {
        "/d:doclang/d:text[1]": texts["a"],
        "/d:doclang/d:heading[1]": texts["b"],
        "/d:doclang/d:text[2]": texts["c"],
        "/d:doclang/d:table[1]": "#/tables/0",
        "/d:doclang/d:text[3]": texts["d"],
        "/d:doclang/d:table[2]": "#/tables/1",
    }
    cells = {
        xpath: (target.item_ref, target.row, target.col)
        for xpath, target in source_map.targets_by_xpath.items()
        if target.kind == "table_cell"
    }
    assert cells == {
        "/d:doclang/d:table[1]/d:fcel[1]": ("#/tables/0", 0, 0),
        "/d:doclang/d:table[1]/d:fcel[2]": ("#/tables/0", 0, 1),
        "/d:doclang/d:table[1]/d:fcel[3]": ("#/tables/0", 1, 0),
        "/d:doclang/d:table[1]/d:fcel[4]": ("#/tables/0", 1, 1),
        "/d:doclang/d:table[2]/d:fcel[1]": ("#/tables/1", 0, 0),
    }
