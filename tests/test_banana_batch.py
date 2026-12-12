import json
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import banana_batch as bb


class BananaBatchTests(unittest.TestCase):
    def test_cost_math_batch_is_half_standard(self):
        std = bb.compute_cost("gemini-nano-banana-3", "standard", 200, 1000, 1120)
        bat = bb.compute_cost("gemini-nano-banana-3", "batch", 200, 1000, 1120)
        self.assertAlmostEqual(bat, std * 0.5, places=6)
        self.assertAlmostEqual(std, 0.0414, places=4)
        self.assertAlmostEqual(bat, 0.0207, places=4)

    def test_build_request_attaches_chroma_style_and_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ref = tdir / "ref.png"
            Image.new("RGB", (8, 8), (120, 90, 60)).save(ref)
            manifest = {
                "model": "gemini-nano-banana-3",
                "style": "Style: cel.",
                "chroma": True,
                "styleReference": "ref.png",
            }
            asset = {"name": "hero", "prompt": "Draw a tortoise.", "aspectRatio": "16:9", "resolution": "2K"}
            style_part = bb.encode_image_part(ref)
            req = bb.build_generate_request(manifest, tdir, asset, style_part)
            parts = req["contents"][0]["parts"]
            self.assertEqual(len(parts), 2)
            self.assertIn("inlineData", parts[0])
            self.assertIn("#FF00FF", parts[1]["text"])
            self.assertIn("Style: cel.", parts[1]["text"])
            self.assertEqual(req["generationConfig"]["imageConfig"]["aspectRatio"], "16:9")
            self.assertEqual(req["generationConfig"]["imageConfig"]["imageSize"], "2K")

    def test_key_magenta_clears_interior_holes_and_slices_strip(self):
        # Create a 120x40 magenta canvas with 2 distinct opaque blocks (one with an interior magenta hole)
        img = Image.new("RGB", (120, 40), (255, 0, 255))
        px = img.load()
        for y in range(8, 34):
            for x in range(10, 40):
                if 18 <= x <= 26 and 16 <= y <= 24:
                    continue  # interior magenta hole
                px[x, y] = (180, 130, 70)
            for x in range(70, 105):
                px[x, y] = (180, 130, 70)

        keyed = bb.key_magenta(img)
        # Interior hole pixel must be fully transparent
        self.assertEqual(keyed.getpixel((22, 20))[3], 0)
        # Solid art pixel must be opaque
        self.assertEqual(keyed.getpixel((14, 14))[3], 255)

        sheet, fw, fh = bb.process_strip(keyed, frames=2, target_h=40)
        self.assertEqual(fh, 40)
        self.assertEqual(sheet.size[0], fw * 2)

    def test_export_from_manifest_writes_webp_and_manifest_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            raw = tdir / "art" / "raw"
            raw.mkdir(parents=True)
            im = Image.new("RGB", (60, 60), (255, 0, 255))
            for y in range(10, 50):
                for x in range(15, 45):
                    im.putpixel((x, y), (90, 140, 70))
            im.save(raw / "prop-test.jpg")

            manifest = {
                "rawDir": "art/raw",
                "outDir": "sprites",
                "assets": [{"name": "prop-test", "prompt": "x", "mode": "single", "frames": 1, "height": 40}],
            }
            out = bb.export_sprites_from_manifest(manifest, tdir)
            self.assertIn("prop-test", out)
            self.assertTrue((tdir / "sprites" / "prop-test.webp").is_file())
            saved = json.loads((tdir / "sprites" / "manifest.json").read_text())
            self.assertEqual(saved["prop-test"]["height"], 40)


if __name__ == "__main__":
    unittest.main()
