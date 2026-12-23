from imagesearch.data import load_gallery


def test_categories_unioned_per_image(coco):
    assert load_gallery(coco)[0].categories == frozenset({7, 8})


def test_images_without_annotations_kept_with_empty_set(coco):
    items = {i.image_id: i for i in load_gallery(coco)}
    assert items[2].categories == frozenset()


def test_order_is_stable(coco):
    assert [i.image_id for i in load_gallery(coco)] == [1, 2, 3]
