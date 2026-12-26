from pathlib import Path

from src.prepare_dataset import (
    CLASS_MAP,
    parse_voc_xml,
    stratified_split_records,
)


def test_parse_voc_xml_filters_incorrect_and_clamps_out_of_bounds(tmp_path: Path) -> None:
    xml_content = """<annotation>
    <folder>images</folder>
    <filename>sample.png</filename>
    <size><width>500</width><height>400</height><depth>3</depth></size>
    <object>
        <name>with_mask</name>
        <bndbox><xmin>50</xmin><ymin>40</ymin><xmax>150</xmax><ymax>160</ymax></bndbox>
    </object>
    <object>
        <name>without_mask</name>
        <bndbox><xmin>-5</xmin><ymin>20</ymin><xmax>520</xmax><ymax>410</ymax></bndbox>
    </object>
    <object>
        <name>mask_weared_incorrect</name>
        <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>60</xmax><ymax>60</ymax></bndbox>
    </object>
    <object>
        <name>with_mask</name>
        <bndbox><xmin>100</xmin><ymin>100</ymin><xmax>100</xmax><ymax>150</ymax></bndbox>
    </object>
</annotation>"""
    xml_path = tmp_path / "sample.xml"
    xml_path.write_text(xml_content, encoding="utf-8")

    boxes, raw_counts = parse_voc_xml(xml_path, img_width=500, img_height=400)

    assert CLASS_MAP == {"with_mask": 0, "without_mask": 1}
    assert raw_counts == {
        "with_mask": 2,
        "without_mask": 1,
        "mask_weared_incorrect": 1,
    }
    assert len(boxes) == 2

    cls0, cx0, cy0, w0, h0 = boxes[0]
    assert cls0 == 0
    assert abs(cx0 - 0.2) < 1e-6
    assert abs(cy0 - 0.25) < 1e-6
    assert abs(w0 - 0.2) < 1e-6
    assert abs(h0 - 0.3) < 1e-6

    cls1, cx1, cy1, w1, h1 = boxes[1]
    assert cls1 == 1
    for val in (cx1, cy1, w1, h1):
        assert 0.0 <= val <= 1.0
    assert w1 > 0.0 and h1 > 0.0
    assert abs(w1 - 1.0) < 1e-6
    assert abs(h1 - 0.95) < 1e-6


def test_stratified_split_disjoint_and_reproducible() -> None:
    records = [
        {"filename": f"img_{i:03d}.png", "has_without_mask": i < 30}
        for i in range(100)
    ]

    split_a = stratified_split_records(records, seed=42, train_ratio=0.70, val_ratio=0.15)
    split_b = stratified_split_records(records, seed=42, train_ratio=0.70, val_ratio=0.15)

    assert len(split_a["train"]) == 70
    assert len(split_a["val"]) == 15
    assert len(split_a["test"]) == 15

    train_names = {r["filename"] for r in split_a["train"]}
    val_names = {r["filename"] for r in split_a["val"]}
    test_names = {r["filename"] for r in split_a["test"]}
    assert train_names.isdisjoint(val_names)
    assert train_names.isdisjoint(test_names)
    assert val_names.isdisjoint(test_names)
    assert len(train_names | val_names | test_names) == 100

    for name in ("train", "val", "test"):
        ratio = sum(r["has_without_mask"] for r in split_a[name]) / len(split_a[name])
        assert abs(ratio - 0.30) <= 0.05

    assert [r["filename"] for r in split_a["train"]] == [r["filename"] for r in split_b["train"]]
    assert [r["filename"] for r in split_a["val"]] == [r["filename"] for r in split_b["val"]]
    assert [r["filename"] for r in split_a["test"]] == [r["filename"] for r in split_b["test"]]
