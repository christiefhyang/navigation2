import xml.etree.ElementTree as ET

from bt2img import convert2dot


def test_subtree_edges():
    xml = ET.ElementTree(ET.fromstring(
        '<root><BehaviorTree ID="Main"><SubTree ID="Child"/></BehaviorTree>'
        '<BehaviorTree ID="Child"><Wait/></BehaviorTree></root>'
    ))
    dot = convert2dot(xml.getroot()[0], xml)
    edges = [line.split() for line in dot.source.splitlines() if ' -> ' in line]
    assert len(edges) == 2
    assert all(edge[0] != edge[2] for edge in edges)
    assert edges[0][2] == edges[1][0]


def test_xml_label():
    xml = ET.ElementTree(ET.fromstring(
        '<BehaviorTree ID="Main"><Wait name="A &amp; B" value="&lt;5"/></BehaviorTree>'
    ))
    svg = convert2dot(xml.getroot(), xml).pipe(format='svg')
    assert b'A &amp; B' in svg
    assert b'&lt;5' in svg
