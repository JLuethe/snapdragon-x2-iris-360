from PIL import Image
from generate import generate
from tests.conftest import repository, tiny_recipes  # noqa: F401
from tests.tiny import WIDTH


def test_cpu_panorama(repository, tiny_recipes, tmp_path):
    path = generate(
        "a quiet harbour at dusk", [], 7, tmp_path / "sample.png", repository
    )
    with Image.open(path) as image:
        assert image.size == (WIDTH, WIDTH // 2)
        assert "equirectangular" in image.info["XML:com.adobe.xmp"]
