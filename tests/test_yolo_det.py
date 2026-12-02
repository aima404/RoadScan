from roadscan.yolo_det import _map_class_names


def test_map_rdd_codes_and_descriptive_class_names():
    names = {
        0: "longitudinal_crack",
        1: "transverse crack",
        2: "D20",
        3: "pothole",
        4: "repair",
    }

    assert _map_class_names(names) == {0: 0, 1: 1, 2: 2, 3: 3}
